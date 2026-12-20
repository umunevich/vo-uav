import numpy as np
import pytest

from src.vio.euroc import datasets_root, load_sequence
from src.vio.frontend import FrontendConfig, MonoVO

# TUM-VI room1, 512x512 equidistant fisheye calibration (dso/camchain.yaml)
K = np.array([[190.97847715128717, 0, 254.93170605935475], [0, 190.9733070521226, 256.8974428996504], [0, 0, 1.0]])
D = np.array([0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202, 0.00020293673591811182])


def test_fisheye_undistort_and_project_round_trip():
    vo = MonoVO(K, D, FrontendConfig(), model="equidistant")
    rng = np.random.default_rng(0)
    th = np.deg2rad(rng.uniform(0, 70, 300))
    ph = rng.uniform(-np.pi, np.pi, 300)
    rays = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    px = vo._project(rays)
    un = vo._undistort(px.astype(np.float32))
    np.testing.assert_allclose(un, rays[:, :2] / rays[:, 2:], atol=1e-3)
    # rotation prediction through the fisheye model, as used by gyro-aided tracking
    from src.vio import so3
    R = so3.exp(np.array([0.02, -0.03, 0.01]))
    pred = vo.predict_rotation(px[th < np.deg2rad(60)].astype(np.float32), R)
    np.testing.assert_allclose(pred, vo._project(rays[th < np.deg2rad(60)] @ R.T), atol=0.05)


def test_fisheye_mask_excludes_wide_angles():
    cfg = FrontendConfig(fisheye_max_angle_deg=75.0)
    vo = MonoVO(K, D, cfg, model="equidistant")
    m = vo._valid_mask((512, 512))
    assert m[257, 255] == 255 and m[0, 0] == 0
    r = 191.0 * np.deg2rad(75.0)
    assert m[257, int(255 + r - 3)] == 255 and m[257, min(511, int(255 + r + 3))] == 0


needs_room1 = pytest.mark.skipif(not (datasets_root() / "tumvi/dataset-room1_512_16/mav0").is_dir(),
                                 reason="TUM-VI room1 not downloaded")


@needs_room1
def test_tumvi_room1_loads_with_fisheye_calibration_and_mocap():
    seq = load_sequence("room1")
    assert seq.cam.model == "equidistant" and seq.cam.width == 512
    np.testing.assert_allclose(seq.cam.K, K)
    # T_BS = inv(T_cam_imu): camera centre ~5-7 cm from the IMU, optical axis roughly along -y of the IMU
    assert 0.03 < np.linalg.norm(seq.cam.t_BC) < 0.12
    assert seq.cam.R_BC[:, 2] @ np.array([0, -1, 0]) > 0.99
    img = seq.load_image(0)
    assert img.dtype == np.uint8 and img.shape == (512, 512)
    gt = seq.ground_truth()
    assert len(gt.t_ns) > 1000 and np.all(np.isnan(gt.v))
    np.testing.assert_allclose(np.linalg.norm(gt.q_wxyz, axis=1), 1.0, atol=1e-3)
    # mocap covers the camera log (room sequences are entirely inside the motion-capture room)
    assert gt.t_ns[0] <= seq.cam_t_ns[10] and gt.t_ns[-1] >= seq.cam_t_ns[-10]
    assert seq.imu.t_ns[0] <= seq.cam_t_ns[1]
