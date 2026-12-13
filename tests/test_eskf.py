import numpy as np

from src.vio import so3
from src.vio.eskf import ErrorStateEKF, EskfConfig
from src.vio.preintegration import GRAVITY

CFG = dict(gyro_noise_density=1.7e-4, accel_noise_density=2e-3, gyro_random_walk=2e-5, accel_random_walk=3e-3)
R_BC = so3.exp(np.array([0.1, -1.5, 0.05]))
T_BC = np.array([-0.02, -0.06, 0.01])


def test_stationary_propagation_keeps_state_and_valid_covariance():
    ekf = ErrorStateEKF(EskfConfig(**CFG), R_BC, T_BC)
    R0 = so3.exp(np.array([0.2, -0.1, 0.5]))
    ekf.initialize(p=np.zeros(3), v=np.zeros(3), R=R0, bg=np.zeros(3), ba=np.zeros(3), lam=0.0)
    for _ in range(1000):  # 5 s at 200 Hz
        ekf.propagate(0.005, np.zeros(3), R0.T @ (-GRAVITY))
    np.testing.assert_allclose(ekf.p, 0.0, atol=1e-9)
    np.testing.assert_allclose(ekf.v, 0.0, atol=1e-9)
    np.testing.assert_allclose(ekf.R, R0, atol=1e-9)
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(ekf.P)) > -1e-12
    assert ekf.P[0, 0] > 0.01**2  # position uncertainty grows without updates


def test_relative_vo_updates_recover_metric_scale():
    """IMU + up-to-scale relative poses: the log-scale converges to the true value."""
    true_scale = 3.0  # metres per VO unit
    dt, T = 0.005, 30.0

    def pos(t):
        return np.array([2 * np.sin(0.5 * t), 1.5 * np.cos(0.35 * t), 0.4 * np.sin(0.8 * t)])

    def vel(t):
        return np.array([np.cos(0.5 * t), -0.525 * np.sin(0.35 * t), 0.32 * np.cos(0.8 * t)])

    def acc(t):
        return np.array([-0.5 * np.sin(0.5 * t), -0.18375 * np.cos(0.35 * t), -0.256 * np.sin(0.8 * t)])

    omega = np.array([0.05, -0.1, 0.2])

    def R_wb(t):
        return so3.exp(omega * t)

    def cam_pose(t):
        return R_wb(t) @ R_BC, pos(t) + R_wb(t) @ T_BC

    ekf = ErrorStateEKF(EskfConfig(**CFG), R_BC, T_BC)
    ekf.initialize(p=pos(0), v=vel(0), R=R_wb(0), bg=np.zeros(3), ba=np.zeros(3),
                   lam=np.log(2.0), sigma_lam=0.5)
    clone_t = 0.0
    rng = np.random.default_rng(0)
    t = 0.0
    k = 0
    while t < T - 1e-9:
        tm = t + dt / 2
        ekf.propagate(dt, omega, R_wb(tm).T @ (acc(tm) - GRAVITY))
        t += dt
        k += 1
        if k % 30 == 0:  # VO at ~6.7 Hz
            R0, c0 = cam_pose(clone_t)
            R1, c1 = cam_pose(t)
            dR = R0.T @ R1
            dp_vo = R0.T @ (c1 - c0) / true_scale + rng.normal(0, 0.002, 3)
            ekf.update_relative_pose(dR, dp_vo)
            ekf.clone()
            clone_t = t
    assert abs(np.exp(ekf.lam) - true_scale) / true_scale < 0.02
    np.testing.assert_allclose(ekf.p, pos(T), atol=0.1)
    assert ekf.n_updates > 100
