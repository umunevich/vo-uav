import numpy as np
import pytest

from src.vio import so3
from src.vio.preintegration import GRAVITY, ImuPreintegrator

DT = 0.005  # 200 Hz, as in EuRoC


def _integrate_const(pre, w, a, T):
    for _ in range(int(round(T / DT))):
        pre.integrate(DT, w, a)


def test_stationary_level_imu_gives_zero_motion():
    pre = ImuPreintegrator()
    _integrate_const(pre, np.zeros(3), -GRAVITY, 2.0)  # accelerometer measures +g upwards
    R_j, v_j, p_j = pre.predict(np.eye(3), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(R_j, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(v_j, 0.0, atol=1e-9)
    np.testing.assert_allclose(p_j, 0.0, atol=1e-9)


def test_stationary_tilted_imu_gives_zero_motion():
    R_wb = so3.exp(np.array([0.3, -0.5, 1.2]))
    f_body = R_wb.T @ (-GRAVITY)
    pre = ImuPreintegrator()
    _integrate_const(pre, np.zeros(3), f_body, 3.0)
    R_j, v_j, p_j = pre.predict(R_wb, np.zeros(3), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(R_j, R_wb, atol=1e-12)
    np.testing.assert_allclose(v_j, 0.0, atol=1e-9)
    np.testing.assert_allclose(p_j, [1.0, 2.0, 3.0], atol=1e-9)


def test_known_angular_rate_gives_known_rotation():
    w = np.array([0.0, 0.0, np.deg2rad(30.0)])  # 30 deg/s yaw
    pre = ImuPreintegrator()
    _integrate_const(pre, w, np.zeros(3), 3.0)
    expected = so3.exp(np.array([0.0, 0.0, np.deg2rad(90.0)]))
    np.testing.assert_allclose(pre.dR, expected, atol=1e-9)
    assert pre.dt == pytest.approx(3.0)


def test_arbitrary_axis_rotation():
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    w = 0.7 * axis
    pre = ImuPreintegrator()
    _integrate_const(pre, w, np.zeros(3), 1.5)
    np.testing.assert_allclose(so3.log(pre.dR), w * 1.5, atol=1e-9)


def test_constant_acceleration_kinematics():
    a_world = np.array([0.4, -0.2, 0.1])
    pre = ImuPreintegrator()
    _integrate_const(pre, np.zeros(3), a_world - GRAVITY, 2.0)
    v0 = np.array([1.0, 0.0, 0.0])
    _, v_j, p_j = pre.predict(np.eye(3), v0, np.zeros(3))
    np.testing.assert_allclose(v_j, v0 + a_world * 2.0, atol=1e-9)
    np.testing.assert_allclose(p_j, v0 * 2.0 + 0.5 * a_world * 4.0, atol=1e-9)


def test_gyro_bias_is_removed():
    bg = np.array([0.01, -0.02, 0.005])
    pre = ImuPreintegrator(bg=bg)
    _integrate_const(pre, bg, -GRAVITY, 5.0)  # gyro reads only its bias
    np.testing.assert_allclose(pre.dR, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(pre.dv, -GRAVITY * 5.0, atol=1e-9)


def test_accel_bias_is_removed():
    ba = np.array([0.1, -0.05, 0.2])
    pre = ImuPreintegrator(ba=ba)
    _integrate_const(pre, np.zeros(3), -GRAVITY + ba, 2.0)
    _, v_j, p_j = pre.predict(np.eye(3), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(v_j, 0.0, atol=1e-9)
    np.testing.assert_allclose(p_j, 0.0, atol=1e-9)


def test_first_order_bias_correction_matches_reintegration():
    rng = np.random.default_rng(1)
    n = 60
    gyro = rng.normal(0, 0.5, (n, 3))
    acc = -GRAVITY + rng.normal(0, 1.0, (n, 3))
    pre = ImuPreintegrator()
    pre.integrate_batch(np.full(n, DT), gyro, acc)

    dbg = np.array([2e-3, -1e-3, 1.5e-3])
    dba = np.array([0.02, 0.01, -0.03])
    dR_c, dv_c, dp_c = pre.corrected(dbg, dba)

    ref = ImuPreintegrator(bg=dbg, ba=dba)
    ref.integrate_batch(np.full(n, DT), gyro, acc)
    assert np.linalg.norm(so3.log(dR_c.T @ ref.dR)) < 1e-6
    np.testing.assert_allclose(dv_c, ref.dv, atol=1e-5)
    np.testing.assert_allclose(dp_c, ref.dp, atol=1e-6)


def test_covariance_grows_and_is_symmetric_psd():
    pre = ImuPreintegrator(gyro_noise_density=1.7e-4, accel_noise_density=2e-3)
    _integrate_const(pre, np.array([0.1, 0.2, -0.1]), -GRAVITY, 1.0)
    c1 = pre.cov.copy()
    _integrate_const(pre, np.array([0.1, 0.2, -0.1]), -GRAVITY, 1.0)
    assert np.all(np.diag(pre.cov) >= np.diag(c1))
    np.testing.assert_allclose(pre.cov, pre.cov.T, atol=1e-15)
    assert np.min(np.linalg.eigvalsh(pre.cov)) > -1e-15
    # Gyro angle random walk: var(theta) = sigma_g^2 * T.
    np.testing.assert_allclose(np.diag(pre.cov)[:3], (1.7e-4) ** 2 * 2.0, rtol=1e-6)
