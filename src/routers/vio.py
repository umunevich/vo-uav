"""VO / VIO on EuRoC sequences read from disk (frames + IMU), streamed over a WebSocket.

The webcam and .mp4 modes have no IMU, so VIO is offered only here.

Protocol of ``/ws/euroc-run?sequence_id=MH_01_easy&mode=vio``:
  server -> ``{"type": "start", sequence_id, mode, n_frames}``
  server -> ``{"type": "progress", frame, n_frames, tracking, vio_initialized, scale, points: [[x, y, z], ...]}``
            (points produced since the previous message; VO in arbitrary units, VIO in metres)
  server -> ``{"type": "done", ...metrics from src.vio.live.summarize}``
  server -> ``{"type": "error", "detail": str}``
Closing the socket stops the run.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from src.vio import live
from src.vio.euroc import SEQUENCE_DIRS, datasets_root, load_sequence

logger = logging.getLogger(__name__)
router = APIRouter(tags=["VIO"])

FLUSH_EVERY_S = 0.1  # batch per-frame poses so the browser plot is not flooded


def _available(seq_dir: Path) -> bool:
    mav0 = seq_dir / "mav0"
    return all((mav0 / rel).is_file() for rel in (
        "cam0/data.csv", "cam0/sensor.yaml", "imu0/data.csv", "imu0/sensor.yaml",
        "state_groundtruth_estimate0/data.csv",
    ))


@router.get("/api/vio/sequences")
def list_sequences() -> list[dict]:
    root = datasets_root()
    out = []
    for sid, rel in SEQUENCE_DIRS.items():
        d = root / rel
        ok = _available(d)
        n = 0
        if ok:
            with (d / "mav0/cam0/data.csv").open(encoding="utf-8") as fh:
                n = sum(1 for line in fh if line.strip() and not line.startswith("#"))
        out.append({"id": sid, "label": f"EuRoC {sid}", "available": ok, "frame_count": n})
    return out


@router.websocket("/ws/euroc-run")
async def euroc_run(websocket: WebSocket,
                    sequence_id: str = Query(...),
                    mode: str = Query("vio", pattern="^(vo|vio)$")):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def put(msg: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, msg)

    def worker() -> None:
        try:
            seq = load_sequence(sequence_id)
        except Exception as exc:  # unknown id, missing files
            put({"type": "error", "detail": f"cannot load {sequence_id}: {exc}"})
            put(None)
            return
        n_frames = len(seq)
        put({"type": "start", "sequence_id": sequence_id, "mode": mode, "n_frames": n_frames})
        pending: list[list[float]] = []
        last_flush = [time.monotonic()]

        def on_frame(ev: dict) -> None:
            if mode == "vio":
                pending.extend(p.tolist() for _t, _R, p in ev["vio_new"])
            elif ev["vo_pose"] is not None:
                pending.append(ev["vo_pose"][1].tolist())
            now = time.monotonic()
            if now - last_flush[0] >= FLUSH_EVERY_S or ev["i"] == n_frames - 1:
                last_flush[0] = now
                put({
                    "type": "progress", "frame": ev["i"] + 1, "n_frames": n_frames,
                    "tracking": "ok" if ev["vo_ok"] else "lost",
                    "vio_initialized": ev["vio_initialized"], "scale": ev["scale"],
                    "points": pending[:],
                })
                pending.clear()

        try:
            result = live.run(seq, mode, on_frame=on_frame, should_stop=stop.is_set,
                              log=lambda m: logger.info("[%s/%s] %s", sequence_id, mode, m.strip()))
            if stop.is_set():
                put(None)
                return
            if pending:
                put({"type": "progress", "frame": n_frames, "n_frames": n_frames, "tracking": None,
                     "vio_initialized": None, "scale": None, "points": pending[:]})
            put({"type": "done", "sequence_id": sequence_id, **live.summarize(seq, mode, result)})
        except Exception as exc:
            logger.exception("EuRoC run failed")
            put({"type": "error", "detail": str(exc)})
        put(None)

    thread = threading.Thread(target=worker, name=f"euroc-{sequence_id}-{mode}", daemon=True)
    thread.start()

    async def watch_disconnect() -> None:
        try:
            while True:
                await websocket.receive_text()  # client sends nothing; returns on close
        except WebSocketDisconnect:
            stop.set()

    watcher = asyncio.create_task(watch_disconnect())
    try:
        while True:
            msg = await queue.get()
            if msg is None:
                break
            await websocket.send_text(json.dumps(msg))
        await websocket.close()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        stop.set()
        watcher.cancel()
