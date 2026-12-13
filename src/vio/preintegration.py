"""On-manifold IMU preintegration (Forster et al., "On-Manifold Preintegration
for Real-Time Visual-Inertial Odometry", T-RO 2017).

Between two frames i and j the measurements are summarised as

    dR_ij = prod Exp((w_k - bg) dt)
    dv_ij = sum dR_ik (a_k - ba) dt
    dp_ij = sum dv_ik dt + 1/2 dR_ik (a_k - ba) dt^2

which do not depend on the (unknown) state at i, so they can be re-used when
the state changes. First-order Jacobians w.r.t. the biases allow cheap bias
correction; a 9x9 covariance over [dtheta, dv, dp] is propagated from the
sensor noise densities.

The world-frame prediction is

    R_j = R_i dR_ij
    v_j = v_i + g T + R_i dv_ij
    p_j = p_i + v_i T + 1/2 g T^2 + R_i dp_ij
"""

from __future__ import annotations

import numpy as np

from src.vio import so3

GRAVITY = np.array([0.0, 0.0, -9.81])


class ImuPreintegrator:
    def __init__(
        self,
        bg: np.ndarray | None = None,
        ba: np.ndarray | None = None,
        *,
        gyro_noise_density: float = 0.0,
        accel_noise_density: float = 0.0,
    ) -> None:
        self.bg = np.zeros(3) if bg is None else np.asarray(bg, dtype=np.float64).copy()
        self.ba = np.zeros(3) if ba is None else np.asarray(ba, dtype=np.float64).copy()
        self.sigma_g = float(gyro_noise_density)
        self.sigma_a = float(accel_noise_density)
        self.reset()

    def reset(self) -> None:
        self.dR = np.eye(3)
        self.dv = np.zeros(3)
        self.dp = np.zeros(3)
        self.dt = 0.0
        self.dR_dbg = np.zeros((3, 3))
        self.dv_dbg = np.zeros((3, 3))
        self.dv_dba = np.zeros((3, 3))
        self.dp_dbg = np.zeros((3, 3))
        self.dp_dba = np.zeros((3, 3))
        self.cov = np.zeros((9, 9))  # order: dtheta, dv, dp
        self._samples: list[tuple[float, np.ndarray, np.ndarray]] = []

    def integrate(self, dt: float, gyro: np.ndarray, acc: np.ndarray) -> None:
        """Add one measurement held constant over ``dt`` seconds."""
        if dt <= 0:
            return
        gyro = np.asarray(gyro, dtype=np.float64).reshape(3)
        acc = np.asarray(acc, dtype=np.float64).reshape(3)
        self._samples.append((dt, gyro.copy(), acc.copy()))

        w = gyro - self.bg
        a = acc - self.ba
        phi = w * dt
        dR_inc = so3.exp(phi)
        Jr = so3.right_jacobian(phi)
        a_skew = so3.skew(a)
        dR = self.dR

        # Covariance (uses quantities at step k, before the state update).
        A = np.eye(9)
        A[0:3, 0:3] = dR_inc.T
        A[3:6, 0:3] = -dR @ a_skew * dt
        A[6:9, 0:3] = -0.5 * dR @ a_skew * dt * dt
        A[6:9, 3:6] = np.eye(3) * dt
        Bg = np.zeros((9, 3))
        Bg[0:3] = Jr * dt
        Ba = np.zeros((9, 3))
        Ba[3:6] = dR * dt
        Ba[6:9] = 0.5 * dR * dt * dt
        # Discrete-time noise variance from continuous densities: sigma_d^2 = sigma^2 / dt.
        Qg = (self.sigma_g**2 / dt) * np.eye(3)
        Qa = (self.sigma_a**2 / dt) * np.eye(3)
        self.cov = A @ self.cov @ A.T + Bg @ Qg @ Bg.T + Ba @ Qa @ Ba.T

        # Bias Jacobians.
        self.dp_dba += self.dv_dba * dt - 0.5 * dR * dt * dt
        self.dp_dbg += self.dv_dbg * dt - 0.5 * dR @ a_skew @ self.dR_dbg * dt * dt
        self.dv_dba += -dR * dt
        self.dv_dbg += -dR @ a_skew @ self.dR_dbg * dt
        self.dR_dbg = dR_inc.T @ self.dR_dbg - Jr * dt

        # Preintegrated measurements.
        self.dp = self.dp + self.dv * dt + 0.5 * dR @ a * dt * dt
        self.dv = self.dv + dR @ a * dt
        self.dR = so3.orthonormalize(dR @ dR_inc)
        self.dt += dt

    def integrate_batch(self, dts: np.ndarray, gyro: np.ndarray, acc: np.ndarray) -> None:
        for dt, g, a in zip(dts, gyro, acc):
            self.integrate(float(dt), g, a)

    # ------------------------------------------------------------------ bias handling
    def corrected(self, bg: np.ndarray, ba: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """First-order bias update of (dR, dv, dp) for new bias estimates."""
        dbg = np.asarray(bg, dtype=np.float64) - self.bg
        dba = np.asarray(ba, dtype=np.float64) - self.ba
        dR = self.dR @ so3.exp(self.dR_dbg @ dbg)
        dv = self.dv + self.dv_dbg @ dbg + self.dv_dba @ dba
        dp = self.dp + self.dp_dbg @ dbg + self.dp_dba @ dba
        return dR, dv, dp

    def repropagate(self, bg: np.ndarray, ba: np.ndarray) -> None:
        """Re-integrate all stored samples with new bias linearisation points."""
        samples = self._samples
        self.bg = np.asarray(bg, dtype=np.float64).copy()
        self.ba = np.asarray(ba, dtype=np.float64).copy()
        self.reset()
        for dt, g, a in samples:
            self.integrate(dt, g, a)

    def predict(
        self,
        R_i: np.ndarray,
        v_i: np.ndarray,
        p_i: np.ndarray,
        gravity: np.ndarray = GRAVITY,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T = self.dt
        R_j = R_i @ self.dR
        v_j = v_i + gravity * T + R_i @ self.dv
        p_j = p_i + v_i * T + 0.5 * gravity * T * T + R_i @ self.dp
        return R_j, v_j, p_j
