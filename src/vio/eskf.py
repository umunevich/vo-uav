"""Loosely coupled error-state EKF fusing IMU (prediction) with monocular VO (update).

Nominal state:  p, v (world), R_wb, b_a, b_g, lam (log of the VO->metric scale),
                plus a *stochastic clone* (p_c, R_c) of the body pose at the time of
                the previous VO measurement.
Error state (22): [dp(3) dv(3) dtheta(3) dba(3) dbg(3) dlam(1) | dp_c(3) dtheta_c(3)],
                  rotation errors are local: R = R_hat Exp(dtheta).

Prediction: every IMU sample (Euler, sample held over dt); the clone is static.
Update:     relative camera motion between the clone time and now, as measured by VO in
            its own (up-to-scale) frame:
                dR_c = R_bc^T R_c^T R R_bc
                dp_c = e^{-lam} R_bc^T R_c^T (p + R t_bc - p_c - R_c t_bc)
            Rotation is scale-free; translation carries the scale. Using relative
            measurements makes the filter insensitive to slow VO drift and to VO
            re-initialisations (a new VO session only needs a new scale).
Jacobians of the measurement are obtained by central differences on the error state
(22 states, cheap at VO rate) to avoid hand-derivation mistakes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.vio import so3
from src.vio.preintegration import GRAVITY

P_, V_, TH_, BA_, BG_, LAM_, PC_, THC_ = (
    slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15), 15, slice(16, 19), slice(19, 22)
)
N_ERR = 22


@dataclass
class EskfConfig:
    gyro_noise_density: float
    accel_noise_density: float
    gyro_random_walk: float
    accel_random_walk: float
    imu_noise_inflation: float = 5.0       # common practice: datasheet values are optimistic
    scale_random_walk: float = 0.02        # 1/sqrt(s), log-scale drift of monocular VO
    vo_rot_sigma: float = 0.01             # rad per axis, relative rotation
    vo_pos_sigma_abs: float = 0.01         # m, relative translation (converted to VO units)
    vo_pos_sigma_rel: float = 0.05         # fraction of the travelled distance
    chi2_gate: float = 22.46               # 6 dof, 99.9 %
    gravity: np.ndarray = field(default_factory=lambda: GRAVITY.copy())


class ErrorStateEKF:
    def __init__(self, cfg: EskfConfig, R_bc: np.ndarray, t_bc: np.ndarray):
        self.cfg = cfg
        self.R_bc = np.asarray(R_bc, dtype=np.float64)
        self.t_bc = np.asarray(t_bc, dtype=np.float64)
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.R = np.eye(3)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.lam = 0.0
        self.p_c = np.zeros(3)
        self.R_c = np.eye(3)
        self.P = np.eye(N_ERR) * 1e-6
        self.n_updates = 0
        self.n_rejected = 0

    # ------------------------------------------------------------------ setup
    def initialize(self, p, v, R, bg, ba, lam, *, sigma_p=0.01, sigma_v=0.1, sigma_th=0.02,
                   sigma_ba=0.3, sigma_bg=0.005, sigma_lam=0.2) -> None:
        self.p, self.v, self.R = np.array(p, float), np.array(v, float), so3.orthonormalize(R)
        self.bg, self.ba, self.lam = np.array(bg, float), np.array(ba, float), float(lam)
        d = np.zeros(N_ERR)
        d[P_] = sigma_p**2
        d[V_] = sigma_v**2
        d[TH_] = sigma_th**2
        d[BA_] = sigma_ba**2
        d[BG_] = sigma_bg**2
        d[LAM_] = sigma_lam**2
        self.P = np.diag(d)
        self.clone()

    def clone(self) -> None:
        """Replace the stochastic clone by the current body pose (with correlations)."""
        self.p_c = self.p.copy()
        self.R_c = self.R.copy()
        J = np.eye(N_ERR)
        J[PC_, :] = 0.0
        J[THC_, :] = 0.0
        J[PC_, P_] = np.eye(3)
        J[THC_, TH_] = np.eye(3)
        self.P = J @ self.P @ J.T

    # ------------------------------------------------------------------ prediction
    def propagate(self, dt: float, gyro: np.ndarray, acc: np.ndarray) -> None:
        if dt <= 0:
            return
        cfg = self.cfg
        infl = cfg.imu_noise_inflation
        a = acc - self.ba
        w = gyro - self.bg
        R = self.R
        a_w = R @ a + cfg.gravity
        phi = w * dt

        F = np.eye(N_ERR)
        F[P_, V_] = np.eye(3) * dt
        F[V_, TH_] = -R @ so3.skew(a) * dt
        F[V_, BA_] = -R * dt
        F[TH_, TH_] = so3.exp(phi).T
        F[TH_, BG_] = -so3.right_jacobian(phi) * dt

        q = np.zeros(N_ERR)
        q[V_] = (infl * cfg.accel_noise_density) ** 2 * dt
        q[TH_] = (infl * cfg.gyro_noise_density) ** 2 * dt
        q[BA_] = (infl * cfg.accel_random_walk) ** 2 * dt
        q[BG_] = (infl * cfg.gyro_random_walk) ** 2 * dt
        q[LAM_] = cfg.scale_random_walk**2 * dt

        self.p = self.p + self.v * dt + 0.5 * a_w * dt * dt
        self.v = self.v + a_w * dt
        self.R = so3.orthonormalize(R @ so3.exp(phi))
        # F is identity outside the first 15 states: update only the affected blocks.
        P = self.P
        Fc = F[:15, :15]
        P[:15, :15] = Fc @ P[:15, :15] @ Fc.T
        P[:15, 15:] = Fc @ P[:15, 15:]
        P[15:, :15] = P[:15, 15:].T
        P[np.diag_indices(N_ERR)] += q
        self.P = 0.5 * (P + P.T)

    def propagate_batch(self, dts, gyros, accs) -> None:
        for dt, g, a in zip(dts, gyros, accs):
            self.propagate(float(dt), g, a)

    # ------------------------------------------------------------------ measurement
    def _predict_rel(self, p, R, lam, p_c, R_c):
        dR = self.R_bc.T @ R_c.T @ R @ self.R_bc
        cam = p + R @ self.t_bc
        cam_c = p_c + R_c @ self.t_bc
        dp = np.exp(-lam) * self.R_bc.T @ R_c.T @ (cam - cam_c)
        return dR, dp

    def _boxplus(self, d: np.ndarray):
        return (
            self.p + d[P_],
            self.R @ so3.exp(d[TH_]),
            self.lam + d[LAM_],
            self.p_c + d[PC_],
            self.R_c @ so3.exp(d[THC_]),
        )

    def relative_motion_metric(self) -> float:
        """Camera displacement since the clone in metres (filter estimate)."""
        cam = self.p + self.R @ self.t_bc
        cam_c = self.p_c + self.R_c @ self.t_bc
        return float(np.linalg.norm(cam - cam_c))

    def relative_motion_sigma(self) -> float:
        """1-sigma of the camera displacement since the clone [m], from the filter covariance
        (position block only; the lever arm adds a negligible orientation term)."""
        P = self.P
        C = P[P_, P_] + P[PC_, PC_] - P[P_, PC_] - P[PC_, P_]
        return float(np.sqrt(max(np.trace(C), 0.0)))

    def update_relative_pose(self, dR_meas: np.ndarray, dp_meas_vo: np.ndarray) -> bool:
        """VO relative pose (clone camera -> current camera), translation in VO units."""
        cfg = self.cfg
        dR_hat, dp_hat = self._predict_rel(self.p, self.R, self.lam, self.p_c, self.R_c)

        def residual(dR_h, dp_h):
            return np.concatenate([so3.log(dR_h.T @ dR_meas), dp_meas_vo - dp_h])

        r = residual(dR_hat, dp_hat)
        H = np.zeros((6, N_ERR))
        eps = 1e-6
        for i in list(range(0, 9)) + [LAM_] + list(range(16, 22)):
            d = np.zeros(N_ERR)
            d[i] = eps
            rp = residual(*self._predict_rel(*self._boxplus(d)))
            rm = residual(*self._predict_rel(*self._boxplus(-d)))
            H[:, i] = -(rp - rm) / (2 * eps)

        dist_m = np.exp(self.lam) * float(np.linalg.norm(dp_meas_vo))
        sig_t = (cfg.vo_pos_sigma_abs + cfg.vo_pos_sigma_rel * dist_m) * np.exp(-self.lam)
        Rn = np.diag([cfg.vo_rot_sigma**2] * 3 + [sig_t**2] * 3)
        S = H @ self.P @ H.T + Rn
        S_inv = np.linalg.inv(S)
        if float(r @ S_inv @ r) > cfg.chi2_gate:
            self.n_rejected += 1
            return False
        K = self.P @ H.T @ S_inv
        dx = K @ r
        IKH = np.eye(N_ERR) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rn @ K.T  # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
        self.n_updates += 1
        return True

    def _inject(self, dx: np.ndarray) -> None:
        self.p = self.p + dx[P_]
        self.v = self.v + dx[V_]
        self.R = so3.orthonormalize(self.R @ so3.exp(dx[TH_]))
        self.ba = self.ba + dx[BA_]
        self.bg = self.bg + dx[BG_]
        self.lam = self.lam + dx[LAM_]
        self.p_c = self.p_c + dx[PC_]
        self.R_c = so3.orthonormalize(self.R_c @ so3.exp(dx[THC_]))

    def reset_scale(self, lam: float, sigma: float) -> None:
        """New VO session: new scale guess, decorrelated from the rest of the state."""
        self.lam = float(lam)
        self.P[LAM_, :] = 0.0
        self.P[:, LAM_] = 0.0
        self.P[LAM_, LAM_] = sigma**2

    def reset_velocity_and_scale(self, v: np.ndarray, lam: float, *, sigma_v: float, sigma_lam: float) -> None:
        """Failure recovery: take velocity and scale from an independent alignment."""
        self.v = np.asarray(v, dtype=np.float64).copy()
        self.lam = float(lam)
        for sl, sig in ((V_, sigma_v), (slice(LAM_, LAM_ + 1), sigma_lam)):
            self.P[sl, :] = 0.0
            self.P[:, sl] = 0.0
            self.P[sl, sl] = np.eye(sl.stop - sl.start) * sig**2

    # ------------------------------------------------------------------ outputs
    def camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.R @ self.R_bc, self.p + self.R @ self.t_bc
