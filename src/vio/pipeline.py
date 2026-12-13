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
    # Failure recovery (VINS-Mono style): re-run the visual-inertial alignment on the current
    # VO session after a session switch or after repeated chi^2 rejections, and reset
    # velocity + scale from it if the filter is unhealthy or disagrees by more than this factor.
    realign_enabled: bool = True
    realign_max_ratio: float = 1.5
    realign_after_rejections: int = 5
    # Metric start of a new VO session: the two-view initialisation of the new session
    # (reference frame -> first tracked frame) is fused as a relative-pose update against
    # the IMU-propagated filter, so its scale comes from the IMU at once instead of
    # being re-estimated from the first ~reacq_min_motion_m of motion.
    session_metric_init: bool = False  # off: see output/dev/session_metric_init (unreliable on EuRoC)
    session_init_sigma_lam: float = 1.0   # prior on the new session's log-scale before the update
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
                 max_frames: int | None = None, log=print,
                 on_frame=None, should_stop=None) -> RunResult:
    """Run the frontend (and the EKF if ``run_vio``) over ``seq``.

    ``on_frame(event)`` is called after every frame with a dict
    ``{i, t_ns, vo_ok, vo_pose, session, vio_new, vio_initialized, scale}`` where
    ``vo_pose`` is ``(R_wc, c_w)`` or ``None`` and ``vio_new`` lists the ``(t_ns, R, p)``
    VIO poses produced by this frame (several on the frame that initialises, because
    the init window is back-filled). ``should_stop()`` is polled before every frame.
    Both are optional and do not change the estimate.
    """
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
    sess_win: list[tuple[int, FrameResult]] = []
    realign_pending = False
    unhealthy = False
    consecutive_rej = 0
    n_realign = 0
    ref_seen = vo.ref_count          # last reference-frame counter seen from the frontend
    ref_clone = None                 # (session, anchor_R, anchor_c) if the clone sits at that reference frame
    n_metric_init, n_metric_init_rej = 0, 0
    ref_t_ns = 0
    t_last_upd_ns = 0  # time of the last accepted VO update (IMU-only dead reckoning since)

    t_vo = 0.0
    t_ekf = 0.0
    n_vio_emitted = 0
    stopped = False

    def emit(i, t_ns, fr):
        nonlocal n_vio_emitted
        if on_frame is None:
            return
        k0, n_vio_emitted = n_vio_emitted, len(vio_traj.t_ns)
        on_frame({
            "i": i, "t_ns": t_ns, "vo_ok": fr.ok,
            "vo_pose": (fr.R_wc, fr.c_w) if fr.ok else None,
            "session": fr.session,
            "vio_new": list(zip(vio_traj.t_ns[k0:], vio_traj.R[k0:], vio_traj.p[k0:])),
            "vio_initialized": initialized,
            "scale": float(np.exp(ekf.lam)) if initialized else None,
        })

    for i in range(n):
        if should_stop is not None and should_stop():
            stopped = True
            n = i
            break
        img = seq.load_image(i)
        t_ns = int(seq.cam_t_ns[i])
        tic = time.perf_counter()
        fr = vo.process(img)
        t_vo += time.perf_counter() - tic
        ref_new = vo.ref_count != ref_seen
        ref_seen = vo.ref_count
        frames.append(fr)
        if fr.ok:
            vo_traj.add(t_ns, fr.R_wc, fr.c_w)
        if not run_vio or t_ns < imu_t0 or t_ns > imu_t1:
            emit(i, t_ns, fr)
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
                        t_last_upd_ns = t_ns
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
            emit(i, t_ns, fr)
            continue

        # ---------------- propagate IMU to this frame
        ekf.propagate_batch(*imu_segment(seq.imu, t_last_ns, t_ns))
        t_last_ns = t_ns

        if fr.ok:
            frames_since_clone += 1
            if fr.session != clone_session:
                # New VO session: its scale is unrelated to the old one; re-acquire.
                n_session_switches += 1
                realign_pending = True
                sess_win = []
                metric_ok = False
                if vio_cfg.session_metric_init and ref_clone is not None and ref_clone[0] == fr.session:
                    # The clone sits at the new session's reference frame, whose VO pose is the
                    # session anchor: fuse reference -> this frame as a relative-pose measurement.
                    _, R_ref, c_ref = ref_clone
                    dp_vo = R_ref.T @ (fr.c_w - c_ref)
                    moved = ekf.relative_motion_metric()
                    sigma_moved = ekf.relative_motion_sigma()
                    if np.linalg.norm(dp_vo) > 1e-9 and moved > 1e-3:
                        ekf.reset_scale(np.log(moved / np.linalg.norm(dp_vo)), vio_cfg.session_init_sigma_lam)
                        metric_ok = ekf.update_relative_pose(R_ref.T @ fr.R_wc, dp_vo)
                        log(f"  t={(t_ns - int(seq.cam_t_ns[0])) * 1e-9:.1f}s session {fr.session} metric init: "
                            f"gap={(t_ns - t_last_upd_ns) * 1e-9:.2f}s ref->init={(t_ns - ref_t_ns) * 1e-9:.2f}s "
                            f"imu_moved={moved:.3f}±{sigma_moved:.3f} m accepted={metric_ok} scale={np.exp(ekf.lam):.4f}")
                    n_metric_init += int(metric_ok)
                    if metric_ok:
                        t_last_upd_ns = t_ns
                    n_metric_init_rej += int(not metric_ok)
                ref_clone = None
                ekf.clone()
                clone_frame, clone_session, frames_since_clone, clone_t_ns = fr, fr.session, 0, t_ns
                reacq, reacq_t0 = (not metric_ok), t_ns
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
                    if _vo_update(ekf, clone_frame, fr):
                        t_last_upd_ns = t_ns
                    ekf.clone()
                    clone_frame, frames_since_clone, clone_t_ns = fr, 0, t_ns
            elif frames_since_clone % vio_cfg.update_stride == 0:
                accepted = _vo_update(ekf, clone_frame, fr)
                if accepted:
                    t_last_upd_ns = t_ns
                consecutive_rej = 0 if accepted else consecutive_rej + 1
                if consecutive_rej >= vio_cfg.realign_after_rejections and not unhealthy:
                    unhealthy, realign_pending = True, True
                if (t_ns - clone_t_ns) * 1e-9 >= vio_cfg.clone_max_age_s or not accepted:
                    ekf.clone()
                    clone_frame, frames_since_clone, clone_t_ns = fr, 0, t_ns

            # ---- recovery: independent visual-inertial alignment on the current VO session
            if vio_cfg.realign_enabled and i % vio_cfg.init_stride == 0:
                if sess_win and (sess_win[-1][1].session != fr.session or i - sess_win[-1][0] != vio_cfg.init_stride):
                    sess_win = []
                sess_win.append((i, fr))
                sess_win = sess_win[-vio_cfg.init_window:]
                if realign_pending and len(sess_win) == vio_cfg.init_window and not reacq:
                    res_a = _align_window(seq, sess_win, R_bc, t_bc)
                    if res_a is not None and res_a.ok:
                        realign_pending = False
                        lam_a = float(np.log(res_a.scale))
                        if unhealthy or abs(lam_a - ekf.lam) > np.log(vio_cfg.realign_max_ratio):
                            # Velocity from the alignment is in the VO-session frame; map it to the
                            # filter world with the current (IMU-propagated) orientation.
                            R_w_vs = ekf.R @ R_bc @ fr.R_wc.T
                            log(f"  t={(t_ns - int(seq.cam_t_ns[0])) * 1e-9:.1f}s re-aligned: scale "
                                f"{np.exp(ekf.lam):.4f} -> {res_a.scale:.4f} (unhealthy={unhealthy})")
                            ekf.reset_velocity_and_scale(R_w_vs @ res_a.velocities_v[-1], lam_a,
                                                         sigma_v=0.1, sigma_lam=0.15)
                            n_realign += 1
                        unhealthy, consecutive_rej = False, 0
                        ekf.clone()
                        clone_frame, frames_since_clone, clone_t_ns = fr, 0, t_ns
        else:
            if vio_cfg.realign_enabled:
                sess_win = []
            if ref_new and vio_cfg.session_metric_init:
                # The frontend took this frame as the reference of its next initialisation:
                # anchor the clone here (no VO updates happen while tracking is lost).
                ekf.clone()
                ref_clone = (fr.session, vo.anchor_R.copy(), vo.anchor_c.copy())
                ref_t_ns = t_ns
        t_ekf += time.perf_counter() - tic
        R_c, p_c = ekf.camera_pose()
        vio_traj.add(t_ns, R_c, p_c)
        vio_log.append((t_ns, fr.session, ekf.lam, ekf.ba.copy(), ekf.bg.copy(), float(np.sqrt(ekf.P[15, 15]))))
        emit(i, t_ns, fr)

    stats = {
        "frames": n,
        "stopped": stopped,
        "vo_ok_frames": int(sum(f.ok for f in frames)),
        "vo_sessions": int(vo.session + 1),
        "vo_ms_per_frame": 1000 * t_vo / max(n, 1),
        "ekf_ms_per_frame": 1000 * t_ekf / max(n, 1),
        "vio_initialized": initialized,
        "vio_init_time_s": init_time_s,
        "vio_updates": ekf.n_updates,
        "vio_rejected": ekf.n_rejected,
        "vio_session_switches": n_session_switches,
        "vio_realignments": n_realign,
        "vio_session_metric_inits": n_metric_init,
        "vio_session_metric_init_rejected": n_metric_init_rej,
        "vio_final_scale": float(np.exp(ekf.lam)) if initialized else float("nan"),
        "vio_final_bg": ekf.bg.tolist(),
        "vio_final_ba": ekf.ba.tolist(),
    }
    return RunResult(vo_traj, vio_traj, frames, stats, vio_log)


def _align_window(seq, window, R_bc, t_bc):
    ts_w = [int(seq.cam_t_ns[k]) for k, _ in window]
    preints = []
    for a, b in zip(ts_w[:-1], ts_w[1:]):
        pre = ImuPreintegrator()
        pre.integrate_batch(*imu_segment(seq.imu, a, b))
        preints.append(pre)
    return visual_inertial_alignment(
        np.array([f.c_w for _, f in window]), [f.R_wc for _, f in window], preints, R_bc, t_bc
    )


def _vo_update(ekf: ErrorStateEKF, f0: FrameResult, f1: FrameResult) -> bool:
    dR = f0.R_wc.T @ f1.R_wc
    dp = f0.R_wc.T @ (f1.c_w - f0.c_w)
    return ekf.update_relative_pose(dR, dp)
