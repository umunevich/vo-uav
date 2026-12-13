import numpy as np

from src.vio import so3
from src.vio.initializer import visual_inertial_alignment
from src.vio.preintegration import GRAVITY, ImuPreintegrator


def _simulate(bg_true, scale_true, R_vw):
    """Smooth 3D trajectory; returns up-to-scale VO poses in frame V and preintegrations."""
    dt = 0.005
    T = 3.0
    ts = np.arange(0, T + 1e-9, dt)

    def pos(t):
        return np.array([np.sin(1.3 * t), 0.5 * np.cos(0.9 * t), 0.3 * np.sin(2.1 * t)])

    def vel(t):
        return np.array([1.3 * np.cos(1.3 * t), -0.45 * np.sin(0.9 * t), 0.63 * np.cos(2.1 * t)])

    def acc(t):
        return np.array([-1.69 * np.sin(1.3 * t), -0.405 * np.cos(0.9 * t), -1.323 * np.sin(2.1 * t)])

    omega = np.array([0.3, -0.2, 0.4])
    R_bc = so3.exp(np.array([0.1, -1.5, 0.05]))
    t_bc = np.array([-0.02, -0.06, 0.01])
    step = 20  # VO frame every 0.1 s
    c_v, R_vc, preints = [], [], []
    pre = None
    for i, t in enumerate(ts):
        R_wb = so3.exp(omega * t)
        if i % step == 0:
            if pre is not None:
                preints.append(pre)
            R_wc = R_wb @ R_bc
            c_w = pos(t) + R_wb @ t_bc
            # VO frame V: rotated w.r.t. world and scaled by 1/scale_true.
            c_v.append(R_vw @ c_w / scale_true)
            R_vc.append(R_vw @ R_wc)
            pre = ImuPreintegrator()
        if i == len(ts) - 1:
            break
        R_mid = so3.exp(omega * (t + dt / 2))
        f = R_mid.T @ (acc(t + dt / 2) - GRAVITY)
        pre.integrate(dt, omega + bg_true, f)
    return np.array(c_v), R_vc, preints, R_bc, t_bc, vel


def test_alignment_recovers_scale_gravity_and_gyro_bias():
    bg_true = np.array([0.01, -0.015, 0.02])
    R_vw = so3.exp(np.array([0.4, 0.2, -0.7]))
    c_v, R_vc, preints, R_bc, t_bc, _ = _simulate(bg_true, 3.0, R_vw)
    res = visual_inertial_alignment(c_v, R_vc, preints, R_bc, t_bc)
    assert res.ok, res.reason
    assert abs(res.scale - 3.0) / 3.0 < 0.01
    np.testing.assert_allclose(res.bg, bg_true, atol=1e-3)
    g_expected = R_vw @ GRAVITY
    assert np.degrees(np.arccos(np.dot(res.g_v, g_expected) / 9.81**2)) < 0.5
    # Gravity-aligned world: rotated gravity points straight down.
    np.testing.assert_allclose(res.R_wv @ res.g_v, [0, 0, -9.81], atol=1e-6)
