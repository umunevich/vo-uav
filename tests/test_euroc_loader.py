from pathlib import Path

import cv2
import numpy as np
import pytest

from src.vio.euroc import imu_segment, load_sequence, resolve_sequence_dir

CAM_YAML = """\
sensor_type: camera
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
        -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
"""

IMU_YAML = """\
sensor_type: imu
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 200
gyroscope_noise_density: 1.6968e-04     # [ rad / s / sqrt(Hz) ]
gyroscope_random_walk: 1.9393e-05
accelerometer_noise_density: 2.0000e-3
accelerometer_random_walk: 3.0000e-3
"""

T0 = 1403715273262142976  # realistic 19-digit ns timestamp (exceeds float64 precision)


@pytest.fixture()
def fake_sequence(tmp_path: Path) -> Path:
    mav0 = tmp_path / "FAKE_01" / "mav0"
    (mav0 / "cam0/data").mkdir(parents=True)
    (mav0 / "imu0").mkdir(parents=True)
    (mav0 / "state_groundtruth_estimate0").mkdir(parents=True)
    (mav0 / "cam0/sensor.yaml").write_text(CAM_YAML)
    (mav0 / "imu0/sensor.yaml").write_text(IMU_YAML)

    cam_ts = [T0 + k * 50_000_000 for k in range(3)]
    lines = ["#timestamp [ns],filename"]
    # Written out of order on purpose: the loader must sort by time.
    for ts in [cam_ts[1], cam_ts[0], cam_ts[2]]:
        lines.append(f"{ts},{ts}.png")
        cv2.imwrite(str(mav0 / "cam0/data" / f"{ts}.png"), np.full((480, 752), ts % 251, np.uint8))
    (mav0 / "cam0/data.csv").write_text("\n".join(lines) + "\n")

    imu_lines = ["#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z"]
    for k in range(25):  # 200 Hz over 120 ms
        ts = T0 + k * 5_000_000
        imu_lines.append(f"{ts},{0.01*k},0,0,0,0,{9.81 + 0.1*k}")
    (mav0 / "imu0/data.csv").write_text("\n".join(imu_lines) + "\n")

    gt = ["#timestamp, p_x, p_y, p_z, q_w, q_x, q_y, q_z, v_x, v_y, v_z, bw_x, bw_y, bw_z, ba_x, ba_y, ba_z"]
    gt.append(f"{T0},1,2,3,1,0,0,0,0,0,0,0,0,0,0,0,0")
    (mav0 / "state_groundtruth_estimate0/data.csv").write_text("\n".join(gt) + "\n")
    return tmp_path / "FAKE_01"


def test_loader_reads_exact_ns_timestamps_sorted(fake_sequence: Path):
    seq = load_sequence(fake_sequence)
    assert seq.cam_t_ns.dtype == np.int64
    assert list(seq.cam_t_ns) == [T0, T0 + 50_000_000, T0 + 100_000_000]
    assert seq.cam_files[0].name == f"{T0}.png"
    assert seq.load_image(1).shape == (480, 752)
    assert int(seq.imu.t_ns[0]) == T0 and len(seq.imu) == 25


def test_loader_parses_calibration_and_noise(fake_sequence: Path):
    seq = load_sequence(fake_sequence)
    np.testing.assert_allclose(seq.cam.K[0], [458.654, 0, 367.215])
    np.testing.assert_allclose(seq.cam.K[1], [0, 457.296, 248.375])
    assert (seq.cam.width, seq.cam.height) == (752, 480)
    assert seq.cam.dist.shape == (4,)
    assert seq.cam.T_BS.shape == (4, 4)
    np.testing.assert_allclose(seq.cam.t_BC, [-0.0216401454975, -0.064676986768, 0.00981073058949])
    # T_BS rotation must be orthonormal.
    np.testing.assert_allclose(seq.cam.R_BC @ seq.cam.R_BC.T, np.eye(3), atol=1e-6)
    assert seq.imu_calib.gyro_noise_density == pytest.approx(1.6968e-4)
    assert seq.imu_calib.accel_random_walk == pytest.approx(3e-3)
    assert seq.imu_calib.rate_hz == 200


def test_ground_truth_is_loaded_lazily(fake_sequence: Path):
    seq = load_sequence(fake_sequence)
    assert seq._gt is None
    gt = seq.ground_truth()
    np.testing.assert_allclose(gt.p[0], [1, 2, 3])
    assert gt.q_wxyz.shape == (1, 4)


def test_imu_segment_covers_interval_exactly(fake_sequence: Path):
    seq = load_sequence(fake_sequence)
    t0, t1 = T0 + 2_500_000, T0 + 52_500_000  # between IMU samples
    dt, gyro, acc = imu_segment(seq.imu, t0, t1)
    assert dt.sum() == pytest.approx(0.05, abs=1e-12)
    assert np.all(dt > 0)
    # Linear ramps: the time-average of the held values equals the analytic mean.
    mean_wx = float(np.sum(dt * gyro[:, 0]) / dt.sum())
    assert mean_wx == pytest.approx(0.01 * (2.5 + 52.5) / 2 / 5, abs=1e-9)
    with pytest.raises(ValueError):
        imu_segment(seq.imu, T0 - 1, t1)


REAL = Path(__file__).resolve().parents[2] / "Datasets"


@pytest.mark.skipif(not (REAL / "vicon_room1/V1_01_easy/mav0").is_dir(), reason="EuRoC V1_01_easy not available")
def test_real_v1_01_easy():
    seq = load_sequence("V1_01_easy", root=REAL)
    assert len(seq) == 2912
    assert abs(np.median(np.diff(seq.cam_t_ns)) - 50_000_000) < 1000
    assert abs(np.median(np.diff(seq.imu.t_ns)) - 5_000_000) < 1000
    # IMU at rest at the start: |acc| close to gravity.
    assert abs(np.linalg.norm(seq.imu.acc[:50].mean(axis=0)) - 9.81) < 0.3
    assert resolve_sequence_dir("V1_01_easy", REAL).name == "V1_01_easy"
