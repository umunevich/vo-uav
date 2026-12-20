import cv2
import numpy as np
import pytest

from src.vio import so3
from src.vio.euroc import datasets_root, imu_segment, load_sequence
from src.vio.frontend import FrontendConfig, MonoVO

K = np.array([[458.654, 0, 367.215], [0, 457.296, 248.375], [0, 0, 1.0]])
DIST = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05])  # EuRoC cam0


def test_predict_rotation_matches_projection_of_rotated_camera():
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(-2, 2, (200, 2)), rng.uniform(2, 8, 200)]   # points in camera-1 frame
    R_21 = so3.exp(np.array([0.03, -0.05, 0.02]))                       # camera-2 <- camera-1
    px1, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, DIST)
    px2, _ = cv2.projectPoints(X @ R_21.T, np.zeros(3), np.zeros(3), K, DIST)
    px1, px2 = px1.reshape(-1, 2), px2.reshape(-1, 2)
    inside = np.all((px1 > 10) & (px1 < [742, 470]), axis=1) & np.all((px2 > 10) & (px2 < [742, 470]), axis=1)
    pred = MonoVO(K, DIST, FrontendConfig()).predict_rotation(px1[inside].astype(np.float32), R_21)
    err = np.linalg.norm(pred - px2[inside], axis=1)
    # cv2.undistortPoints is iterative: ~1e-5 px typically, up to ~0.1 px in the strongly distorted corners
    assert np.median(err) < 1e-3 and np.max(err) < 0.25


needs_v2 = pytest.mark.skipif(not (datasets_root() / "vicon_room2/V2_03_difficult/mav0").is_dir(),
                              reason="EuRoC V2_03_difficult not downloaded")


@needs_v2
def test_gyro_prior_predicts_real_tracks_better_than_no_motion():
    """Sign/frame check on real data: tracks found by plain KLT should be closer to the
    gyro-rotated prediction than to their previous position during fast rotation."""
    seq = load_sequence("V2_03_difficult")
    vo = MonoVO(seq.cam.K, seq.cam.dist, FrontendConfig())
    R_bc = seq.cam.R_BC
    err_prior, err_zero = [], []
    for i in range(200, 400):
        img = seq.load_image(i)
        if i > 200 and len(vo.px) > 30:
            dts, gyr, _ = imu_segment(seq.imu, int(seq.cam_t_ns[i - 1]), int(seq.cam_t_ns[i]))
            dR = np.eye(3)
            for dt, w in zip(dts, gyr):
                dR = dR @ so3.exp(w * dt)
            if np.linalg.norm(so3.log(dR)) > np.radians(1.5):          # >= 30 deg/s at 20 Hz
                R_cur_prev = (R_bc.T @ dR @ R_bc).T
                p0 = vo.px.reshape(-1, 1, 2)
                p1, st, _ = cv2.calcOpticalFlowPyrLK(vo.prev_img, img, p0, None, **vo.lk_params)
                ok = st.ravel() == 1
                pred = vo.predict_rotation(vo.px, R_cur_prev)
                err_prior.append(np.median(np.linalg.norm(pred[ok] - p1.reshape(-1, 2)[ok], axis=1)))
                err_zero.append(np.median(np.linalg.norm(vo.px[ok] - p1.reshape(-1, 2)[ok], axis=1)))
        vo.process(img)
    assert len(err_prior) >= 10
    assert np.median(err_prior) < 0.5 * np.median(err_zero)
