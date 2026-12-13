"""Learned gyroscope correction (stage 2).

A small *causal* dilated 1-D CNN looks at a window of past raw IMU samples
(gyro + accelerometer, 6 channels) and outputs a corrected angular rate

    w_hat = (I + C) w_raw + d(window)

with ``C`` a learned 3x3 calibration matrix and ``d`` the CNN correction (noise and
bias). The idea and the loss follow Brossard, Bonnabel & Barrau, "Denoising IMU
gyroscopes with deep learning for open-loop attitude estimation", RA-L 2020:
the network is trained on orientation *increments* integrated over short windows
(16 and 32 samples), compared with ground-truth increments, which avoids having to
differentiate noisy ground truth.

Ground truth is used only to build training targets on *training* sequences; the
evaluation splits by sequence (leave-one-sequence-out).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from torch import nn

from src.vio.euroc import EurocSequence

IMU_DT = 0.005


# ---------------------------------------------------------------------------- data
@dataclass
class ImuGtSeq:
    name: str
    t_ns: np.ndarray        # (N,)
    imu: np.ndarray         # (N, 6) gyro, acc
    R_gt: np.ndarray        # (N, 3, 3) body->world at IMU timestamps
    dt: np.ndarray          # (N,) seconds to the next sample (last = median)
    gt_bias_g: np.ndarray   # (3,) mean GT gyro bias over the sequence (training baseline only)


def build_imu_gt(seq: EurocSequence) -> ImuGtSeq:
    """IMU samples inside the ground-truth span with GT orientation slerped to IMU times."""
    gt = seq.ground_truth()
    t = seq.imu.t_ns
    m = (t >= gt.t_ns[0]) & (t <= gt.t_ns[-1])
    t = t[m]
    q_xyzw = gt.q_wxyz[:, [1, 2, 3, 0]]
    slerp = Slerp((gt.t_ns - gt.t_ns[0]) * 1e-9, Rotation.from_quat(q_xyzw))
    R = slerp((t - gt.t_ns[0]) * 1e-9).as_matrix()
    imu = np.hstack([seq.imu.gyro[m], seq.imu.acc[m]])
    dt = np.diff(t) * 1e-9
    dt = np.append(dt, np.median(dt))
    return ImuGtSeq(seq.name, t, imu, R, dt, gt.bg.mean(axis=0))


# ---------------------------------------------------------------------------- SO(3) in torch
def so3_exp(phi: torch.Tensor) -> torch.Tensor:
    theta = phi.norm(dim=-1, keepdim=True).unsqueeze(-1)  # (...,1,1)
    K = torch.zeros(phi.shape[:-1] + (3, 3), dtype=phi.dtype, device=phi.device)
    x, y, z = phi[..., 0], phi[..., 1], phi[..., 2]
    K[..., 0, 1], K[..., 0, 2] = -z, y
    K[..., 1, 0], K[..., 1, 2] = z, -x
    K[..., 2, 0], K[..., 2, 1] = -y, x
    eye = torch.eye(3, dtype=phi.dtype, device=phi.device).expand_as(K)
    small = theta < 1e-6
    th = torch.where(small, torch.ones_like(theta), theta)
    A = torch.where(small, 1 - theta**2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - theta**2 / 24, (1 - torch.cos(th)) / th**2)
    return eye + A * K + B * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((tr - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    theta = torch.acos(cos)
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    scale = torch.where(theta < 1e-4, 0.5 + theta**2 / 12, theta / (2 * torch.sin(theta)))
    return scale.unsqueeze(-1) * w


def increments(R: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Pairwise products: level k holds non-overlapping increments of 2**k samples."""
    out = []
    cur = R
    for _ in range(levels):
        n = cur.shape[-3] // 2 * 2
        cur = cur[..., 0:n:2, :, :] @ cur[..., 1:n:2, :, :]
        out.append(cur)
    return out


# ---------------------------------------------------------------------------- model
class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class GyroCorrector(nn.Module):
    def __init__(self, channels=(16, 32, 64, 64), kernel=7, dilations=(1, 4, 16, 64),
                 dropout=0.1, out_scale=0.05):
        super().__init__()
        layers = []
        cin = 6
        for c, d in zip(channels, dilations):
            layers += [CausalConv(cin, c, kernel, d), nn.GELU(), nn.Dropout(dropout)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(cin, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.C = nn.Parameter(torch.zeros(3, 3))
        self.out_scale = out_scale
        self.register_buffer("mu", torch.zeros(6))
        self.register_buffer("sigma", torch.ones(6))
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)

    def forward(self, imu: torch.Tensor) -> torch.Tensor:
        """imu: (B, T, 6) raw [gyro, acc] -> corrected gyro (B, T, 3)."""
        x = ((imu - self.mu) / self.sigma).transpose(1, 2)
        d = self.head(self.body(x)).transpose(1, 2) * self.out_scale
        w = imu[..., :3]
        return w + w @ self.C.T + d


def orientation_loss(w_hat, R_gt, dt, start: int, levels=(4, 5), huber=0.005):
    """Huber loss on integrated orientation increments (2**4=16 and 2**5=32 samples)."""
    R_hat = so3_exp(w_hat[:, start:] * dt[:, start:, None])
    R_gt = R_gt[:, start:]
    dR_gt = R_gt[:, :-1].transpose(-1, -2) @ R_gt[:, 1:]
    R_hat = R_hat[:, :-1]
    top = max(levels)
    inc_hat = increments(R_hat, top)
    inc_gt = increments(dR_gt, top)
    loss = 0.0
    for lv in levels:
        err = so3_log(inc_gt[lv - 1].transpose(-1, -2) @ inc_hat[lv - 1])
        loss = loss + nn.functional.huber_loss(err, torch.zeros_like(err), delta=huber) / huber
    return loss


@dataclass
class TrainConfig:
    seed: int = 0
    steps: int = 1500
    batch: int = 8
    crop: int = 4000          # 20 s
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.15
    eval_every: int = 100
    init_bias_from_train: bool = True


def _tensors(s: ImuGtSeq, sl: slice):
    return (torch.tensor(s.imu[sl], dtype=torch.float32),
            torch.tensor(s.R_gt[sl], dtype=torch.float32),
            torch.tensor(s.dt[sl], dtype=torch.float32))


def train_model(train_seqs: list[ImuGtSeq], cfg: TrainConfig, log=print) -> tuple[GyroCorrector, dict]:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = GyroCorrector()
    warm = model.receptive_field
    tr, va = [], []
    for s in train_seqs:
        cut = int(len(s.t_ns) * (1 - cfg.val_fraction))
        tr.append(_tensors(s, slice(0, cut)))
        va.append(_tensors(s, slice(max(cut - warm, 0), len(s.t_ns))))  # warm-up overlaps train part
    allimu = torch.cat([t[0] for t in tr])
    model.mu.copy_(allimu.mean(0))
    model.sigma.copy_(allimu.std(0) + 1e-6)
    if cfg.init_bias_from_train:
        # Residual learning: start from "raw minus the mean training-set gyro bias".
        b = np.mean([s.gt_bias_g for s in train_seqs], axis=0)
        with torch.no_grad():
            model.head.bias.copy_(torch.tensor(-b / model.out_scale, dtype=torch.float32))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    best = (float("inf"), None, -1)
    history = []
    for step in range(1, cfg.steps + 1):
        model.train()
        imus, Rs, dts = [], [], []
        for _ in range(cfg.batch):
            imu, R, dt = tr[rng.integers(len(tr))]
            a = int(rng.integers(0, len(imu) - cfg.crop))
            imus.append(imu[a:a + cfg.crop])
            Rs.append(R[a:a + cfg.crop])
            dts.append(dt[a:a + cfg.crop])
        imu, R, dt = torch.stack(imus), torch.stack(Rs), torch.stack(dts)
        loss = orientation_loss(model(imu), R, dt, start=warm)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([orientation_loss(model(i[None]), r[None], d[None], start=warm).item()
                                    for i, r, d in va]))
            history.append((step, float(loss.item()), vl))
            if vl < best[0]:
                best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, step)
            log(f"    step {step:5d} train {loss.item():.4f} val {vl:.4f}")
    model.load_state_dict(best[1])
    model.eval()
    return model, {"best_val": best[0], "best_step": best[2], "history": history}


@torch.no_grad()
def correct_gyro(model: GyroCorrector, gyro: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """Causal inference over a whole sequence (each output uses only past samples)."""
    model.eval()
    imu = torch.tensor(np.hstack([gyro, acc]), dtype=torch.float32)[None]
    return model(imu)[0].double().numpy()


# ---------------------------------------------------------------------------- gyro-only metrics
def integrate_gyro(R0: np.ndarray, gyro: np.ndarray, dt: np.ndarray) -> np.ndarray:
    from src.vio import so3

    out = np.empty((len(gyro), 3, 3))
    R = R0.copy()
    for k in range(len(gyro)):
        out[k] = R
        R = R @ so3.exp(gyro[k] * dt[k])
    return out


def attitude_errors(R_est: np.ndarray, R_gt: np.ndarray, t_ns: np.ndarray, window_s: float = 10.0) -> dict:
    """AOE: RMSE of the full orientation error; AYE: RMSE of yaw error (open-loop integration
    from the GT initial attitude); ROE: mean orientation drift accumulated over ``window_s``."""
    E = np.einsum("nji,njk->nik", R_gt, R_est)  # R_gt^T R_est
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(E).as_rotvec(), axis=1))
    yaw_gt = np.arctan2(R_gt[:, 1, 0], R_gt[:, 0, 0])
    yaw_est = np.arctan2(R_est[:, 1, 0], R_est[:, 0, 0])
    dyaw = np.degrees(np.angle(np.exp(1j * (yaw_est - yaw_gt))))
    step = int(round(window_s / IMU_DT))
    rel = []
    for a in range(0, len(R_est) - step, step // 2):
        dg = R_gt[a].T @ R_gt[a + step]
        de = R_est[a].T @ R_est[a + step]
        rel.append(np.degrees(np.linalg.norm(Rotation.from_matrix(dg.T @ de).as_rotvec())))
    return {
        "aoe_deg": float(np.sqrt(np.mean(ang**2))),
        "aye_deg": float(np.sqrt(np.mean(dyaw**2))),
        "roe10_deg": float(np.mean(rel)) if rel else float("nan"),
        "final_deg": float(ang[-1]),
    }
