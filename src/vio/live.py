"""Run VO or VIO on an EuRoC sequence for the web UI.

Frames and IMU are read from disk by the backend (a browser has no IMU stream),
so this is the only place where the VO/VIO toggle is meaningful.

Ground truth is used **only** in :func:`summarize`, after the run, for metrics.
These are quick numpy metrics for the UI; the numbers reported in
``output/vio_results.md`` come from ``scripts/run_vio_eval.py`` (evo).
"""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from src.vio import so3
from src.vio.euroc import EurocSequence
from src.vio.euroc import load_sequence  # noqa: F401  (re-exported for callers)
from src.vio.pipeline import RunResult, Trajectory, run_sequence

Mode = Literal["vo", "vio"]


def run(seq: EurocSequence, mode: Mode, *, on_frame=None, should_stop=None,
        max_frames: int | None = None, log: Callable[[str], None] = lambda _m: None) -> RunResult:
    if mode not in ("vo", "vio"):
        raise ValueError(f"unknown mode {mode!r}")
    return run_sequence(seq, run_vio=(mode == "vio"), max_frames=max_frames,
                        on_frame=on_frame, should_stop=should_stop, log=log)


def gt_camera_centres(seq: EurocSequence, t_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GT camera centres (body pose composed with T_BS) at ``t_ns``.

    Returns ``(centres, valid)``: timestamps outside the GT span are marked invalid.
    Position is interpolated linearly, orientation taken from the nearest GT sample
    (200 Hz, and the lever arm is a few cm, so the error is sub-millimetre).
    """
    gt = seq.ground_truth()
    t = np.asarray(t_ns, np.int64)
    valid = (t >= gt.t_ns[0]) & (t <= gt.t_ns[-1])
    x, q = gt.t_ns.astype(np.float64), t.astype(np.float64)
    p_b = np.stack([np.interp(q, x, gt.p[:, k]) for k in range(3)], axis=1)
    idx = np.clip(np.searchsorted(gt.t_ns, t), 0, len(gt.t_ns) - 1)
    prev = np.clip(idx - 1, 0, None)
    idx = np.where(np.abs(gt.t_ns[prev] - t) < np.abs(gt.t_ns[idx] - t), prev, idx)
    t_bc = seq.cam.t_BC
    centres = np.array([pb + so3.quat_wxyz_to_R(gt.q_wxyz[j]) @ t_bc for pb, j in zip(p_b, idx)])
    return centres, valid


def align(src: np.ndarray, dst: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama: ``dst ≈ s R src + t``; ``s = 1`` when ``with_scale`` is False (SE(3))."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, d, Vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var = float(np.mean(np.sum(a ** 2, axis=1)))
    s = float(np.trace(np.diag(d) @ S) / var) if with_scale and var > 1e-12 else 1.0
    return s, R, mu_d - s * R @ mu_s


def _path_length(p: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) if len(p) > 1 else 0.0


def summarize(seq: EurocSequence, mode: Mode, result: RunResult) -> dict:
    """Metrics against GT. VO: Sim(3) alignment (scale from GT — an oracle). VIO: SE(3) only."""
    traj: Trajectory = result.vio if mode == "vio" else result.vo
    t_ns, p, _ = traj.arrays()
    out: dict = {"mode": mode, "n_poses": int(len(t_ns)), "stats": _jsonable(result.stats)}
    if len(t_ns) < 3:
        out["error"] = "too few poses to evaluate (VIO not initialised or VO lost)"
        return out
    gt_c, valid = gt_camera_centres(seq, t_ns)
    t_ns, p, gt_c = t_ns[valid], p[valid], gt_c[valid]
    if len(t_ns) < 3:
        out["error"] = "estimate does not overlap the ground-truth time span"
        return out

    sim3 = mode == "vo"
    s, R, t = align(p, gt_c, with_scale=sim3)
    est = (s * (R @ p.T)).T + t
    err = np.linalg.norm(est - gt_c, axis=1)
    # Scale error is reported for both modes from a separate Sim(3) fit; for VIO it measures the
    # filter's metric scale, for VO it is meaningless (arbitrary units), so only the factor is given.
    s_sim3 = align(p, gt_c, with_scale=True)[0]
    gt_len = _path_length(gt_c)
    out.update({
        "alignment": "Sim(3) (scale from GT — oracle)" if sim3 else "SE(3) (no scale from GT)",
        "ate_rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "ate_median_m": float(np.median(err)),
        "ate_max_m": float(np.max(err)),
        "sim3_scale": s_sim3,
        "scale_err_pct": None if sim3 else float(100.0 * (1.0 / s_sim3 - 1.0)),
        "gt_path_length_m": gt_len,
        "est_path_length_m": _path_length(est),
        "end_error_m": float(err[-1]),
        "end_error_pct": float(100.0 * err[-1] / gt_len) if gt_len > 0 else None,
        "aligned_positions": est.tolist(),
        "ground_truth_positions": gt_c.tolist(),
    })
    return out


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            v = float(v)
            out[k] = None if not np.isfinite(v) else v
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        else:
            out[k] = v
    return out
