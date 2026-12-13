"""Run VO-only and VIO on an EuRoC sequence.

Both modes share the same monocular frontend (``MonoVO``), so the comparison
isolates the contribution of the IMU. Ground truth is *not* used here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.vio import so3
from src.vio.eskf import ErrorStateEKF, EskfConfig
from src.vio.euroc import EurocSequence, imu_segment
from src.vio.frontend import FrontendConfig, FrameResult, MonoVO
from src.vio.initializer import visual_inertial_alignment
from src.vio.preintegration import ImuPreintegrator


@dataclass
class VioConfig:
    init_window: int = 16             # VO samples used for alignment (4 s)
    init_stride: int = 5              # frames between samples (0.25 s); shorter gaps bias s low (noisy regressor)
    init_min_acc_std: float = 0.25    # m/s^2, excitation needed before trying alignment
    update_stride: int = 3            # VO update every N frames (0.15 s)
    clone_max_age_s: float = 1.0      # keep the clone (relative-pose anchor) up to this age [s]
    reacq_min_motion_m: float = 0.15  # metres moved before re-estimating scale of a new VO session
    reacq_max_time_s: float = 3.0
    eskf: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    t_ns: list[int] = field(default_factory=list)
    p: list[np.ndarray] = field(default_factory=list)       # camera centre
    R: list[np.ndarray] = field(default_factory=list)       # camera -> world

    def add(self, t, R, p):
        self.t_ns.append(int(t))
        self.R.append(np.asarray(R, float))
        self.p.append(np.asarray(p, float))

    def arrays(self):
        return np.array(self.t_ns, dtype=np.int64), np.array(self.p), np.array(self.R)


@dataclass
class RunResult:
    vo: Trajectory
    vio: Trajectory
    vo_frames: list[FrameResult]
    stats: dict
    vio_log: list = field(default_factory=list)  # per-frame (t_ns, lam, ba, bg, sigma_lam)


def run_sequence(seq: EurocSequence, *, fe_cfg: FrontendConfig | None = None,
                 vio_cfg: VioConfig | None = None, run_vio: bool = True,
                 max_frames: int | None = None, log=print) -> RunResult:
    fe_cfg = fe_cfg or FrontendConfig()
    vio_cfg = vio_cfg or VioConfig()
    cam = seq.cam
    R_bc, t_bc = cam.R_BC, cam.t_BC
    ic = seq.imu_calib
    ekf_cfg = EskfConfig(
        gyro_noise_density=ic.gyro_noise_density,
        accel_noise_density=ic.accel_noise_density,
        gyro_random_walk=ic.gyro_random_walk,
        accel_random_walk=ic.accel_random_walk,
        **vio_cfg.eskf,
    )

    vo = MonoVO(cam.K, cam.dist, fe_cfg)
    vo_traj, vio_traj = Trajectory(), Trajectory()
    frames: list[FrameResult] = []
    n = len(seq) if max_frames is None else min(len(seq), max_frames)
    # Frames before the first IMU sample cannot be fused; VO still runs on them.
    imu_t0, imu_t1 = int(seq.imu.t_ns[0]), int(seq.imu.t_ns[-1])

    ekf = ErrorStateEKF(ekf_cfg, R_bc, t_bc)
    initialized = False
    init_time_s = float("nan")
    t_last_ns: int | None = None
    clone_frame: FrameResult | None = None
    clone_session = -1
    clone_t_ns = 0
    frames_since_clone = 0
    reacq = False
    reacq_t0 = 0
    n_session_switches = 0
    window: list[tuple[int, FrameResult]] = []
    vio_log: list = []

    t_vo = 0.0
    t_ekf = 0.0
    for i in range(n):
        img = seq.load_image(i)
        t_ns = int(seq.cam_t_ns[i])
        tic = time.perf_counter()
        fr = vo.process(img)
        t_vo += time.perf_counter() - tic
        frames.append(fr)
        if fr.ok:
            vo_traj.add(t_ns, fr.R_wc, fr.c_w)
        if not run_vio or t_ns < imu_t0 or t_ns > imu_t1:
            continue

        tic = time.perf_counter()
        if not initialized:
            # ---------------- collect an initialisation window (single VO session)
            if fr.ok and (i % vio_cfg.init_stride == 0):
                if window and (window[-1][1].session != fr.session or i - window[-1][0] != vio_cfg.init_stride):
                    window = []
                window.append((i, fr))
                window = window[-vio_cfg.init_window:]
            elif not fr.ok:
                window = []
            if len(window) == vio_cfg.init_window:
                ts_w = [int(seq.cam_t_ns[k]) for k, _ in window]
                m = (seq.imu.t_ns >= ts_w[0]) & (seq.imu.t_ns <= ts_w[-1])
                acc_std = float(np.std(np.linalg.norm(seq.imu.acc[m], axis=1)))
                if acc_std >= vio_cfg.init_min_acc_std:
                    preints = []
                    for a, b in zip(ts_w[:-1], ts_w[1:]):
                        pre = ImuPreintegrator()
                        pre.integrate_batch(*imu_segment(seq.imu, a, b))
                        preints.append(pre)
                    res = visual_inertial_alignment(
                        np.array([f.c_w for _, f in window]), [f.R_wc for _, f in window], preints, R_bc, t_bc
                    )
                    if res.ok:
                        s, R_wv = res.scale, res.R_wv
                        last = window[-1][1]
                        R_wc = R_wv @ last.R_wc
                        R_wb = R_wc @ R_bc.T
                        cam_w = R_wv @ (s * last.c_w)
                        ekf.initialize(
                            p=cam_w - R_wb @ t_bc,
                            v=R_wv @ res.velocities_v[-1],
                            R=R_wb, bg=res.bg, ba=np.zeros(3), lam=np.log(s),
                        )
                        # Back-fill the window with the aligned VO poses (estimate, not GT).
                        for k, f in window[:-1]:
                            vio_traj.add(seq.cam_t_ns[k], R_wv @ f.R_wc, R_wv @ (s * f.c_w))
                        initialized = True
                        init_time_s = (t_ns - int(seq.cam_t_ns[0])) * 1e-9
                        t_last_ns = t_ns
                        clone_frame, clone_session, frames_since_clone = last, last.session, 0
                        clone_t_ns = t_ns
                        log(f"  VIO initialised at t={init_time_s:.2f}s: scale={s:.4f}, "
                            f"bg={np.round(res.bg, 4)}, acc_std={acc_std:.2f}")
                    else:
                        log(f"  init attempt rejected: {res.reason}")
                        window = window[vio_cfg.init_window // 4:]
            t_ekf += time.perf_counter() - tic
            if initialized:
                R_c, p_c = ekf.camera_pose()
                vio_traj.add(t_ns, R_c, p_c)
            continue

        # ---------------- propagate IMU to this frame
        ekf.propagate_batch(*imu_segment(seq.imu, t_last_ns, t_ns))
        t_last_ns = t_ns

        if fr.ok:
            frames_since_clone += 1
            if fr.session != clone_session:
                # New VO session: its scale is unrelated to the old one; re-acquire.
                n_session_switches += 1
                ekf.clone()
                clone_frame, clone_session, frames_since_clone, clone_t_ns = fr, fr.session, 0, t_ns
                reacq, reacq_t0 = True, t_ns
            elif reacq:
                moved = ekf.relative_motion_metric()
                vo_moved = float(np.linalg.norm(fr.c_w - clone_frame.c_w))
                waited = (t_ns - reacq_t0) * 1e-9
                if (moved >= vio_cfg.reacq_min_motion_m or waited >= vio_cfg.reacq_max_time_s) and vo_moved > 1e-9:
                    # The frontend's own stitching may have rescaled this session; we compare the
                    # metric motion predicted by the IMU-driven filter with the VO motion.
                    sigma = 0.15 if moved >= vio_cfg.reacq_min_motion_m else 0.5
                    ekf.reset_scale(np.log(moved / vo_moved), sigma)
                    reacq = False
                    _vo_update(ekf, clone_frame, fr)
                    ekf.clone()
                    clone_frame, frames_since_clone, clone_t_ns = fr, 0, t_ns
            elif frames_since_clone % vio_cfg.update_stride == 0:
                _vo_update(ekf, clone_frame, fr)
                if (t_ns - clone_t_ns) * 1e-9 >= vio_cfg.clone_max_age_s:
                    ekf.clone()
                    clone_frame, frames_since_clone, clone_t_ns = fr, 0, t_ns
        t_ekf += time.perf_counter() - tic
        R_c, p_c = ekf.camera_pose()
        vio_traj.add(t_ns, R_c, p_c)
        vio_log.append((t_ns, fr.session, ekf.lam, ekf.ba.copy(), ekf.bg.copy(), float(np.sqrt(ekf.P[15, 15]))))

    stats = {
        "frames": n,
        "vo_ok_frames": int(sum(f.ok for f in frames)),
        "vo_sessions": int(vo.session + 1),
        "vo_ms_per_frame": 1000 * t_vo / max(n, 1),
        "ekf_ms_per_frame": 1000 * t_ekf / max(n, 1),
        "vio_initialized": initialized,
        "vio_init_time_s": init_time_s,
        "vio_updates": ekf.n_updates,
        "vio_rejected": ekf.n_rejected,
        "vio_session_switches": n_session_switches,
        "vio_final_scale": float(np.exp(ekf.lam)) if initialized else float("nan"),
        "vio_final_bg": ekf.bg.tolist(),
        "vio_final_ba": ekf.ba.tolist(),
    }
    return RunResult(vo_traj, vio_traj, frames, stats, vio_log)


def _vo_update(ekf: ErrorStateEKF, f0: FrameResult, f1: FrameResult) -> bool:
    dR = f0.R_wc.T @ f1.R_wc
    dp = f0.R_wc.T @ (f1.c_w - f0.c_w)
    return ekf.update_relative_pose(dR, dp)
