"""Visual-inertial initialisation in the spirit of VINS-Mono (Qin et al., T-RO 2018).

Input: a window of up-to-scale VO camera poses (one VO session) and the IMU
preintegrated between consecutive window frames. Output: gyro bias, metric scale
of the VO session, gravity direction (hence roll/pitch) and per-frame velocities.

Steps
1. Gyro bias: minimise sum || Log( (R_bk^T R_bk+1)^T dR_k(bg) ) ||^2 (linearised).
2. Linear alignment in the VO frame V with unknowns x = [v_0..v_n, g^V, s]:
       s (c_k+1 - c_k) - v_k T - 1/2 g T^2 = R_bk dp_k + (R_bk+1 - R_bk) t_bc
       v_k+1 - v_k - g T                    = R_bk dv_k
   (v_k is expressed in V, body position = s c - R_b t_bc.)
3. Gravity refinement: enforce |g| = 9.81 by re-solving on the 2-D tangent plane.

No ground truth is used. The accelerometer bias is assumed 0 at this stage (as in
VINS-Mono); the EKF estimates it afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.vio import so3
from src.vio.preintegration import ImuPreintegrator

G_NORM = 9.81


@dataclass
class InitResult:
    ok: bool
    reason: str
    scale: float = float("nan")
    bg: np.ndarray | None = None
    g_v: np.ndarray | None = None          # gravity in the VO frame
    velocities_v: np.ndarray | None = None  # (n, 3) body velocities in the VO frame
    R_wv: np.ndarray | None = None          # rotation VO frame -> gravity-aligned world


def _tangent_basis(g: np.ndarray) -> np.ndarray:
    a = g / np.linalg.norm(g)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    b1 = np.cross(a, tmp)
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(a, b1)
    return np.stack([b1, b2], axis=1)


def gravity_alignment_rotation(g_v: np.ndarray) -> np.ndarray:
    """Smallest rotation R_wv with R_wv g_v / |g_v| = (0, 0, -1)."""
    a = g_v / np.linalg.norm(g_v)
    b = np.array([0.0, 0.0, -1.0])
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3) if c > 0 else so3.exp(np.array([np.pi, 0.0, 0.0]))
    return so3.exp(v / s * np.arctan2(s, c))


def estimate_gyro_bias(R_vb: list[np.ndarray], preints: list[ImuPreintegrator]) -> np.ndarray:
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for k, pre in enumerate(preints):
        R_rel = R_vb[k].T @ R_vb[k + 1]
        J = pre.dR_dbg
        r = so3.log(pre.dR.T @ R_rel)
        A += J.T @ J
        b += J.T @ r
    return np.linalg.solve(A, b)


def _solve_linear(c, R_vb, preints, t_bc, g_fixed_basis=None, g0=None):
    n = len(c)
    nv = 3 * n
    if g_fixed_basis is None:
        n_x = nv + 3 + 1
    else:
        n_x = nv + 2 + 1
    rows_A, rows_b = [], []
    for k, pre in enumerate(preints):
        T = pre.dt
        Ak = np.zeros((6, n_x))
        bk = np.zeros(6)
        # position equation
        Ak[0:3, 3 * k:3 * k + 3] = -np.eye(3) * T
        Ak[0:3, -1] = c[k + 1] - c[k]
        rhs_p = R_vb[k] @ pre.dp + (R_vb[k + 1] - R_vb[k]) @ t_bc
        # velocity equation
        Ak[3:6, 3 * k:3 * k + 3] = -np.eye(3)
        Ak[3:6, 3 * (k + 1):3 * (k + 1) + 3] = np.eye(3)
        rhs_v = R_vb[k] @ pre.dv
        if g_fixed_basis is None:
            Ak[0:3, nv:nv + 3] = -0.5 * np.eye(3) * T * T
            Ak[3:6, nv:nv + 3] = -np.eye(3) * T
        else:
            B = g_fixed_basis
            Ak[0:3, nv:nv + 2] = -0.5 * B * T * T
            Ak[3:6, nv:nv + 2] = -B * T
            rhs_p = rhs_p + 0.5 * g0 * T * T
            rhs_v = rhs_v + g0 * T
        bk[0:3] = rhs_p
        bk[3:6] = rhs_v
        # Weight rows roughly by 1/T so long and short intervals contribute similarly.
        w = 1.0 / max(T, 1e-3)
        rows_A.append(Ak * w)
        rows_b.append(bk * w)
    A = np.vstack(rows_A)
    b = np.concatenate(rows_b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    return x


def visual_inertial_alignment(
    c_v: np.ndarray,
    R_vc: list[np.ndarray],
    preints: list[ImuPreintegrator],
    R_bc: np.ndarray,
    t_bc: np.ndarray,
) -> InitResult:
    """Align an up-to-scale VO window with IMU preintegration.

    ``c_v[k]``/``R_vc[k]``: camera centre and camera->VO rotation of window frame k.
    ``preints[k]``: IMU preintegrated from frame k to k+1 (zero initial biases).
    """
    n = len(c_v)
    if n < 4 or len(preints) != n - 1:
        return InitResult(False, "window too short")
    R_vb = [R @ R_bc.T for R in R_vc]

    bg = estimate_gyro_bias(R_vb, preints)
    if np.linalg.norm(bg) > 0.1:
        return InitResult(False, f"implausible gyro bias {bg}")
    for pre in preints:
        pre.repropagate(bg, pre.ba)

    x = _solve_linear(c_v, R_vb, preints, t_bc)
    s = float(x[-1])
    g = x[3 * n:3 * n + 3]
    if s <= 0:
        return InitResult(False, f"negative scale {s:.4f}")
    if abs(np.linalg.norm(g) - G_NORM) > 2.0:
        return InitResult(False, f"gravity magnitude {np.linalg.norm(g):.2f} far from 9.81")

    # Gravity refinement on the sphere |g| = 9.81.
    for _ in range(4):
        g0 = g / np.linalg.norm(g) * G_NORM
        B = _tangent_basis(g0)
        x = _solve_linear(c_v, R_vb, preints, t_bc, g_fixed_basis=B, g0=g0)
        g = g0 + B @ x[3 * n:3 * n + 2]
        s = float(x[-1])
    g = g / np.linalg.norm(g) * G_NORM
    if s <= 0:
        return InitResult(False, f"negative refined scale {s:.4f}")

    vel = x[:3 * n].reshape(n, 3)
    return InitResult(
        ok=True,
        reason="ok",
        scale=s,
        bg=bg,
        g_v=g,
        velocities_v=vel,
        R_wv=gravity_alignment_rotation(g),
    )


@dataclass
class SessionAlignment:
    ok: bool
    scale: float = float("nan")
    v_last_v: np.ndarray | None = None    # velocity at the last sample, VO-session frame
    sigma_lam: float = float("inf")       # 1-sigma of log(scale) from the least-squares fit


def align_session_known_gravity(
    c_v: np.ndarray,
    R_vc: list[np.ndarray],
    preints: list[ImuPreintegrator],
    R_bc: np.ndarray,
    t_bc: np.ndarray,
    g_v: np.ndarray,
) -> SessionAlignment:
    """Scale and velocities of a short VO session with gravity already known.

    Used after a VO session switch while the filter is running: its attitude is still
    well constrained (gyro + gravity), so the gravity direction in the session frame ``g_v``
    is known, and only the velocities and the scale are unknown. Unlike a ratio of the
    filter's IMU-predicted motion to the VO motion, this does not depend on the filter's
    velocity, which can be badly off after seconds of IMU-only dead reckoning.
    ``preints`` must be integrated with the filter's current bias estimates.
    """
    n = len(c_v)
    if n < 4 or len(preints) != n - 1:
        return SessionAlignment(False)
    R_vb = [R @ R_bc.T for R in R_vc]
    nv = 3 * n
    rows_A, rows_b = [], []
    for k, pre in enumerate(preints):
        T = pre.dt
        Ak = np.zeros((6, nv + 1))
        Ak[0:3, 3 * k:3 * k + 3] = -np.eye(3) * T
        Ak[0:3, -1] = c_v[k + 1] - c_v[k]
        rhs_p = R_vb[k] @ pre.dp + (R_vb[k + 1] - R_vb[k]) @ t_bc + 0.5 * g_v * T * T
        Ak[3:6, 3 * k:3 * k + 3] = -np.eye(3)
        Ak[3:6, 3 * (k + 1):3 * (k + 1) + 3] = np.eye(3)
        rhs_v = R_vb[k] @ pre.dv + g_v * T
        w = 1.0 / max(T, 1e-3)
        rows_A.append(Ak * w)
        rows_b.append(np.concatenate([rhs_p, rhs_v]) * w)
    A, b = np.vstack(rows_A), np.concatenate(rows_b)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    s = float(x[-1])
    if not np.isfinite(s) or s <= 0:
        return SessionAlignment(False)
    dof = max(len(b) - len(x), 1)
    sigma2 = float(np.sum((A @ x - b) ** 2)) / dof
    try:
        cov_s = sigma2 * float(np.linalg.inv(A.T @ A)[-1, -1])
    except np.linalg.LinAlgError:
        return SessionAlignment(False)
    return SessionAlignment(True, s, x[3 * (n - 1):3 * n].copy(), float(np.sqrt(max(cov_s, 0.0))) / s)
