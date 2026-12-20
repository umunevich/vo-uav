"""EuRoC MAV loader for the ASL folder format.

Layout (per sequence)::

    <root>/mav0/cam0/sensor.yaml
    <root>/mav0/cam0/data.csv            # timestamp [ns], filename
    <root>/mav0/cam0/data/<ts>.png
    <root>/mav0/imu0/sensor.yaml
    <root>/mav0/imu0/data.csv            # ts [ns], w_x,w_y,w_z [rad/s], a_x,a_y,a_z [m/s^2]
    <root>/mav0/state_groundtruth_estimate0/data.csv   # ts, p, q(wxyz), v, b_w, b_a

TUM-VI (Schubert et al., 2018) in its EuRoC-style export (``dataset-roomN_512_16``) is read by the
same ``load_sequence``: ``mav0/cam0``, ``mav0/imu0``, motion-capture ground truth in
``mav0/mocap0/data.csv`` (ts, p, q(wxyz) of the IMU) and the calibration in ``dso/camchain.yaml``
(Kalibr: ``T_cam_imu``, equidistant fisheye) and ``dso/imu_config.yaml``. Its 16-bit images are
read as 8-bit.

All timestamps are kept as int64 nanoseconds. Frames follow the EuRoC convention:
``T_BS`` maps sensor coordinates into the body frame (body == IMU for EuRoC).
Ground truth is only exposed for *evaluation*; the estimators never read it.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

# Known sequences -> path relative to the datasets root (matches the ETH archive layout).
SEQUENCE_DIRS: dict[str, str] = {
    "MH_01_easy": "machine_hall/MH_01_easy",
    "MH_02_easy": "machine_hall/MH_02_easy",
    "MH_03_medium": "machine_hall/MH_03_medium",
    "MH_04_difficult": "machine_hall/MH_04_difficult",
    "MH_05_difficult": "machine_hall/MH_05_difficult",
    "V1_01_easy": "vicon_room1/V1_01_easy",
    "V1_02_medium": "vicon_room1/V1_02_medium",
    "V1_03_difficult": "vicon_room1/V1_03_difficult",
    "V2_01_easy": "vicon_room2/V2_01_easy",
    "V2_02_medium": "vicon_room2/V2_02_medium",
    "V2_03_difficult": "vicon_room2/V2_03_difficult",
    # TUM-VI (512x512, 16-bit, EuRoC-style export). room1 is the development sequence for
    # adapting the loader; room2..room6 are held out.
    **{f"room{k}": f"tumvi/dataset-room{k}_512_16" for k in range(1, 7)},
}


@dataclass(frozen=True)
class CameraCalib:
    K: np.ndarray            # 3x3 intrinsics
    dist: np.ndarray         # radtan: (k1, k2, p1, p2); equidistant: (k1, k2, k3, k4)
    width: int
    height: int
    rate_hz: float
    T_BS: np.ndarray         # 4x4, camera -> body
    model: str = "radtan"    # "radtan" (EuRoC) or "equidistant" (Kannala-Brandt fisheye, TUM-VI)

    @property
    def R_BC(self) -> np.ndarray:
        return self.T_BS[:3, :3]

    @property
    def t_BC(self) -> np.ndarray:
        """Camera optical centre expressed in the body (IMU) frame [m]."""
        return self.T_BS[:3, 3]


@dataclass(frozen=True)
class ImuCalib:
    T_BS: np.ndarray
    rate_hz: float
    gyro_noise_density: float     # rad / s / sqrt(Hz)
    gyro_random_walk: float       # rad / s^2 / sqrt(Hz)
    accel_noise_density: float    # m / s^2 / sqrt(Hz)
    accel_random_walk: float      # m / s^3 / sqrt(Hz)


@dataclass(frozen=True)
class ImuData:
    t_ns: np.ndarray   # (N,) int64
    gyro: np.ndarray   # (N, 3) rad/s, sensor frame
    acc: np.ndarray    # (N, 3) m/s^2, sensor frame

    def __len__(self) -> int:
        return len(self.t_ns)


@dataclass(frozen=True)
class GroundTruth:
    t_ns: np.ndarray        # (N,)
    p: np.ndarray           # (N, 3) body position in world [m]
    q_wxyz: np.ndarray      # (N, 4) body orientation (body -> world)
    v: np.ndarray           # (N, 3)
    bg: np.ndarray          # (N, 3)
    ba: np.ndarray          # (N, 3)


@dataclass
class EurocSequence:
    name: str
    root: Path
    cam_t_ns: np.ndarray
    cam_files: list[Path]
    cam: CameraCalib
    imu_calib: ImuCalib
    imu: ImuData
    gt_csv: Path | None = None
    gt_format: str = "euroc"      # "euroc": state_groundtruth_estimate0; "mocap": ts, p, q only
    _gt: GroundTruth | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.cam_t_ns)

    def load_image(self, index: int) -> np.ndarray:
        img = cv2.imread(str(self.cam_files[index]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.cam_files[index])
        return img

    def ground_truth(self) -> GroundTruth:
        """Ground truth — for evaluation only (never passed to the estimators)."""
        if self._gt is None:
            if self.gt_format == "mocap":
                self._gt = load_mocap_ground_truth(self.gt_csv)
            else:
                self._gt = load_ground_truth(self.gt_csv)
        return self._gt

    @property
    def has_ground_truth(self) -> bool:
        return self.gt_csv is not None and self.gt_csv.is_file()


def datasets_root() -> Path:
    env = os.environ.get("EUROC_DATASETS_PATH")
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parents[3] / "Datasets").resolve()


def resolve_sequence_dir(name_or_path: str | Path, root: Path | None = None) -> Path:
    """Accept a known sequence id (e.g. ``MH_01_easy``) or a direct path containing ``mav0``."""
    p = Path(name_or_path)
    if (p / "mav0").is_dir():
        return p.resolve()
    base = root or datasets_root()
    name = str(name_or_path)
    if name in SEQUENCE_DIRS and (base / SEQUENCE_DIRS[name] / "mav0").is_dir():
        return (base / SEQUENCE_DIRS[name]).resolve()
    for cand in base.glob(f"**/{name}/mav0"):
        return cand.parent.resolve()
    raise FileNotFoundError(f"EuRoC sequence '{name_or_path}' not found under {base}")


def _read_csv_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            rows.append([c.strip() for c in row])
    return rows


def _matrix_from_yaml(node: dict) -> np.ndarray:
    return np.asarray(node["data"], dtype=np.float64).reshape(int(node["rows"]), int(node["cols"]))


def load_camera_calib(sensor_yaml: Path) -> CameraCalib:
    cfg = yaml.safe_load(sensor_yaml.read_text(encoding="utf-8"))
    if cfg.get("camera_model", "pinhole") != "pinhole":
        raise ValueError(f"Unsupported camera model: {cfg.get('camera_model')}")
    if cfg.get("distortion_model", "radial-tangential") != "radial-tangential":
        raise ValueError(f"Unsupported distortion model: {cfg.get('distortion_model')}")
    fu, fv, cu, cv_ = (float(x) for x in cfg["intrinsics"])
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv_], [0.0, 0.0, 1.0]])
    width, height = (int(x) for x in cfg["resolution"])
    return CameraCalib(
        K=K,
        dist=np.asarray(cfg.get("distortion_coefficients", [0, 0, 0, 0]), dtype=np.float64),
        width=width,
        height=height,
        rate_hz=float(cfg.get("rate_hz", 20.0)),
        T_BS=_matrix_from_yaml(cfg["T_BS"]),
    )


def load_imu_calib(sensor_yaml: Path) -> ImuCalib:
    cfg = yaml.safe_load(sensor_yaml.read_text(encoding="utf-8"))
    return ImuCalib(
        T_BS=_matrix_from_yaml(cfg["T_BS"]),
        rate_hz=float(cfg.get("rate_hz", 200.0)),
        gyro_noise_density=float(cfg["gyroscope_noise_density"]),
        gyro_random_walk=float(cfg["gyroscope_random_walk"]),
        accel_noise_density=float(cfg["accelerometer_noise_density"]),
        accel_random_walk=float(cfg["accelerometer_random_walk"]),
    )


def load_imu(data_csv: Path) -> ImuData:
    rows = _read_csv_rows(data_csv)
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    vals = np.array([[float(x) for x in r[1:7]] for r in rows], dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t, vals = t[order], vals[order]
    keep = np.concatenate([[True], np.diff(t) > 0])  # drop duplicate timestamps
    return ImuData(t_ns=t[keep], gyro=vals[keep, 0:3], acc=vals[keep, 3:6])


def load_ground_truth(data_csv: Path) -> GroundTruth:
    rows = _read_csv_rows(data_csv)
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    vals = np.array([[float(x) for x in r[1:17]] for r in rows], dtype=np.float64)
    return GroundTruth(
        t_ns=t,
        p=vals[:, 0:3],
        q_wxyz=vals[:, 3:7],
        v=vals[:, 7:10],
        bg=vals[:, 10:13],
        ba=vals[:, 13:16],
    )


def load_mocap_ground_truth(data_csv: Path) -> GroundTruth:
    """TUM-VI motion capture: ts, p, q(wxyz) of the IMU; no velocity or biases (NaN)."""
    rows = _read_csv_rows(data_csv)
    t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    vals = np.array([[float(x) for x in r[1:8]] for r in rows], dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t, vals = t[order], vals[order]
    nan = np.full((len(t), 3), np.nan)
    return GroundTruth(t_ns=t, p=vals[:, 0:3], q_wxyz=vals[:, 3:7], v=nan, bg=nan, ba=nan.copy())


def _load_tumvi(seq_dir: Path) -> EurocSequence:
    mav0 = seq_dir / "mav0"
    chain = yaml.safe_load((seq_dir / "dso/camchain.yaml").read_text(encoding="utf-8"))["cam0"]
    if chain.get("camera_model") != "pinhole" or chain.get("distortion_model") != "equidistant":
        raise ValueError(f"Unexpected TUM-VI camera model {chain.get('camera_model')}/{chain.get('distortion_model')}")
    fu, fv, cu, cv_ = (float(x) for x in chain["intrinsics"])
    width, height = (int(x) for x in chain["resolution"])
    T_cam_imu = np.asarray(chain["T_cam_imu"], dtype=np.float64)
    cam = CameraCalib(
        K=np.array([[fu, 0.0, cu], [0.0, fv, cv_], [0.0, 0.0, 1.0]]),
        dist=np.asarray(chain["distortion_coeffs"], dtype=np.float64),
        width=width, height=height, rate_hz=20.0,
        T_BS=np.linalg.inv(T_cam_imu),               # camera -> IMU (body)
        model="equidistant",
    )
    icfg = yaml.safe_load((seq_dir / "dso/imu_config.yaml").read_text(encoding="utf-8"))
    imu_calib = ImuCalib(   # the dataset's recommended (inflated) noise values
        T_BS=np.eye(4), rate_hz=float(icfg.get("update_rate", 200.0)),
        gyro_noise_density=float(icfg["gyroscope_noise_density"]),
        gyro_random_walk=float(icfg["gyroscope_random_walk"]),
        accel_noise_density=float(icfg["accelerometer_noise_density"]),
        accel_random_walk=float(icfg["accelerometer_random_walk"]),
    )
    rows = _read_csv_rows(mav0 / "cam0/data.csv")
    cam_t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    files = [mav0 / "cam0/data" / r[1] for r in rows]
    order = np.argsort(cam_t, kind="stable")
    return EurocSequence(
        name=seq_dir.name, root=seq_dir, cam_t_ns=cam_t[order], cam_files=[files[i] for i in order],
        cam=cam, imu_calib=imu_calib, imu=load_imu(mav0 / "imu0/data.csv"),
        gt_csv=mav0 / "mocap0/data.csv", gt_format="mocap",
    )


def load_sequence(name_or_path: str | Path, root: Path | None = None) -> EurocSequence:
    seq_dir = resolve_sequence_dir(name_or_path, root)
    if (seq_dir / "dso/camchain.yaml").is_file() and not (seq_dir / "mav0/cam0/sensor.yaml").is_file():
        return _load_tumvi(seq_dir)
    mav0 = seq_dir / "mav0"
    rows = _read_csv_rows(mav0 / "cam0/data.csv")
    cam_t = np.array([int(r[0]) for r in rows], dtype=np.int64)
    files = [mav0 / "cam0/data" / r[1] for r in rows]
    order = np.argsort(cam_t, kind="stable")
    imu_calib = load_imu_calib(mav0 / "imu0/sensor.yaml")
    if not np.allclose(imu_calib.T_BS, np.eye(4)):
        raise ValueError("Expected the IMU to define the body frame (T_BS = I) as in EuRoC")
    return EurocSequence(
        name=seq_dir.name,
        root=seq_dir,
        cam_t_ns=cam_t[order],
        cam_files=[files[i] for i in order],
        cam=load_camera_calib(mav0 / "cam0/sensor.yaml"),
        imu_calib=imu_calib,
        imu=load_imu(mav0 / "imu0/data.csv"),
        gt_csv=mav0 / "state_groundtruth_estimate0/data.csv",
    )


def imu_segment(imu: ImuData, t0_ns: int, t1_ns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IMU samples covering ``[t0, t1]`` as piecewise-constant intervals.

    Returns ``(dt_s, gyro, acc)`` where each row is the measurement held over
    ``dt_s[i]`` seconds. Interval boundaries at ``t0``/``t1`` use linearly
    interpolated measurements so frame timestamps need not coincide with IMU ones.
    """
    if t1_ns <= t0_ns:
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
    t = imu.t_ns
    if t0_ns < t[0] or t1_ns > t[-1]:
        raise ValueError("Requested interval lies outside the IMU log")

    def interp(tq: int) -> tuple[np.ndarray, np.ndarray]:
        j = int(np.searchsorted(t, tq, side="right")) - 1
        j = min(max(j, 0), len(t) - 2)
        a = (tq - t[j]) / float(t[j + 1] - t[j])
        return (
            (1 - a) * imu.gyro[j] + a * imu.gyro[j + 1],
            (1 - a) * imu.acc[j] + a * imu.acc[j + 1],
        )

    inner = np.nonzero((t > t0_ns) & (t < t1_ns))[0]
    times = np.concatenate([[t0_ns], t[inner], [t1_ns]])
    g0, a0 = interp(t0_ns)
    gyro = np.vstack([g0[None], imu.gyro[inner]]) if len(inner) else g0[None]
    acc = np.vstack([a0[None], imu.acc[inner]]) if len(inner) else a0[None]
    # Midpoint of each interval: average of measurements at both ends.
    g1, a1 = interp(t1_ns)
    g_next = np.vstack([gyro[1:], g1[None]])
    a_next = np.vstack([acc[1:], a1[None]])
    dt = np.diff(times).astype(np.float64) * 1e-9
    return dt, 0.5 * (gyro + g_next), 0.5 * (acc + a_next)
