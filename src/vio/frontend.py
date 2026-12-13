"""Keyframe-based monocular VO with a consistent up-to-scale map.

Re-uses the feature machinery of the legacy VO (Shi-Tomasi corners, pyramidal
Lucas-Kanade with a forward-backward check, replenishment in empty image
regions), but estimates motion differently:

1. **Initialisation** – two-view essential matrix between a reference frame and
   the first frame with enough parallax; the baseline defines one VO unit.
   Inlier tracks are triangulated into landmarks.
2. **Tracking** – every frame is localised by PnP-RANSAC against the existing
   landmarks (refined with Levenberg-Marquardt). Scale therefore propagates
   through the map instead of being guessed per frame.
3. **Keyframes** – when parallax since the last keyframe is large enough or too
   few landmarks remain, tracks without a landmark are triangulated between their
   anchor keyframe and the current frame (angle / depth / reprojection checks),
   and new corners are detected.
4. **Recovery** – after ``max_lost`` consecutive failures the VO re-initialises
   as a new *session*. The new session is attached to the last good pose and its
   scale is chosen so that the median landmark depth matches the previous session
   (a heuristic; the true scale is unobservable for VO alone).

Geometry is done in undistorted normalised image coordinates (radial-tangential
model from the calibration); images are tracked in raw form.

Pose convention: ``R_wc`` (camera -> VO world) and ``c_w`` (camera centre) in
VO units. No IMU data and no ground truth are used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FrontendConfig:
    max_corners: int = 400
    quality_level: float = 0.01
    min_distance: int = 15
    block_size: int = 7
    lk_win: int = 21
    lk_levels: int = 4
    fb_threshold_px: float = 2.0
    ransac_px: float = 1.0
    init_min_parallax_px: float = 25.0
    init_min_inliers: int = 60
    init_min_angle_deg: float = 1.0
    pnp_min_inliers: int = 15
    pnp_reproj_px: float = 2.0
    kf_parallax_px: float = 20.0
    kf_min_landmarks: int = 120
    kf_max_frames: int = 15
    tri_min_angle_deg: float = 1.0
    tri_max_reproj_px: float = 2.0
    max_lost: int = 3


@dataclass
class FrameResult:
    ok: bool
    R_wc: np.ndarray | None
    c_w: np.ndarray | None
    session: int
    n_tracks: int
    n_inliers: int
    is_keyframe: bool
    state: str  # initializing | ok | lost


class MonoVO:
    def __init__(self, K: np.ndarray, dist: np.ndarray | None, cfg: FrontendConfig | None = None):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.zeros(4) if dist is None else np.asarray(dist, dtype=np.float64)
        self.cfg = cfg or FrontendConfig()
        self.f = float(0.5 * (self.K[0, 0] + self.K[1, 1]))
        self.lk_params = dict(
            winSize=(self.cfg.lk_win, self.cfg.lk_win),
            maxLevel=self.cfg.lk_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.session = -1
        self._next_lm = 0
        self._reset_session(anchor_R=np.eye(3), anchor_c=np.zeros(3), scale_ref_depth=None)
        self.last_good_R = np.eye(3)
        self.last_good_c = np.zeros(3)
        self.last_median_depth: float | None = None

    # ------------------------------------------------------------------ helpers
    def _reset_session(self, anchor_R, anchor_c, scale_ref_depth):
        self.session += 1
        self.initialized = False
        self.prev_img: np.ndarray | None = None
        self.px = np.zeros((0, 2), np.float32)       # current pixel positions of tracks
        self.lm = np.zeros(0, np.int64)              # landmark id per track (-1: none)
        self.anchor_un = np.zeros((0, 2))            # normalised obs at anchor keyframe
        self.anchor_kf = np.zeros(0, np.int64)       # anchor keyframe index per track
        self.landmarks: dict[int, np.ndarray] = {}
        self.kf_poses: list[tuple[np.ndarray, np.ndarray]] = []  # (R_cw, t_cw) per keyframe
        self.kf_px: np.ndarray | None = None          # pixels of tracks at last KF (for parallax)
        self.kf_track_ids: np.ndarray | None = None
        self.track_uid = np.zeros(0, np.int64)
        self._next_uid = 0
        self.frames_since_kf = 0
        self.lost = 0
        self.R_cw = np.eye(3)
        self.t_cw = np.zeros(3)
        self.anchor_R = anchor_R
        self.anchor_c = anchor_c
        self.scale_ref_depth = scale_ref_depth
        self.session_scale = 1.0

    def _undistort(self, px: np.ndarray) -> np.ndarray:
        if len(px) == 0:
            return np.zeros((0, 2))
        return cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), self.K, self.dist).reshape(-1, 2)

    def _detect(self, img: np.ndarray, existing: np.ndarray, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 2), np.float32)
        mask = np.full(img.shape, 255, np.uint8)
        for p in existing:
            cv2.circle(mask, (int(p[0]), int(p[1])), self.cfg.min_distance, 0, -1)
        pts = cv2.goodFeaturesToTrack(
            img, maxCorners=n, qualityLevel=self.cfg.quality_level,
            minDistance=self.cfg.min_distance, blockSize=self.cfg.block_size, mask=mask,
        )
        return np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2).astype(np.float32)

    def _add_tracks(self, new_px: np.ndarray, kf_index: int) -> None:
        if len(new_px) == 0:
            return
        n = len(new_px)
        self.px = np.vstack([self.px, new_px])
        self.lm = np.concatenate([self.lm, -np.ones(n, np.int64)])
        self.anchor_un = np.vstack([self.anchor_un, self._undistort(new_px)])
        self.anchor_kf = np.concatenate([self.anchor_kf, np.full(n, kf_index, np.int64)])
        self.track_uid = np.concatenate([self.track_uid, np.arange(self._next_uid, self._next_uid + n)])
        self._next_uid += n

    def _keep(self, mask: np.ndarray) -> None:
        self.px = self.px[mask]
        self.lm = self.lm[mask]
        self.anchor_un = self.anchor_un[mask]
        self.anchor_kf = self.anchor_kf[mask]
        self.track_uid = self.track_uid[mask]

    def predict_rotation(self, px: np.ndarray, R_cur_prev: np.ndarray) -> np.ndarray:
        """Pixel positions after a pure camera rotation (bearing f_cur = R_cur_prev f_prev),
        through the distortion model. Points rotated behind the camera keep their position."""
        if len(px) == 0:
            return px.astype(np.float32)
        un = self._undistort(px)
        f = np.hstack([un, np.ones((len(un), 1))]) @ R_cur_prev.T
        out = px.astype(np.float64).copy()
        front = f[:, 2] > 1e-3
        if front.any():
            proj, _ = cv2.projectPoints(f[front], np.zeros(3), np.zeros(3), self.K, self.dist)
            out[front] = proj.reshape(-1, 2)
        return out.astype(np.float32)

    def _track(self, img: np.ndarray, R_cur_prev: np.ndarray | None = None) -> None:
        if len(self.px) == 0 or self.prev_img is None:
            return
        p0 = self.px.reshape(-1, 1, 2)
        if R_cur_prev is None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_img, img, p0, None, **self.lk_params)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev_img, p1, None, **self.lk_params)
        else:
            # Rotation prior (e.g. from a gyroscope) as the initial flow, both directions.
            flags = self.lk_params.get("flags", 0) | cv2.OPTFLOW_USE_INITIAL_FLOW
            lk = {**self.lk_params, "flags": flags}
            p1 = self.predict_rotation(self.px, R_cur_prev).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_img, img, p0, p1, **lk)
            p0r = self.predict_rotation(p1.reshape(-1, 2), R_cur_prev.T).reshape(-1, 1, 2)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(img, self.prev_img, p1, p0r, **lk)
        fb = np.linalg.norm(p0.reshape(-1, 2) - p0r.reshape(-1, 2), axis=1)
        h, w = img.shape
        p1 = p1.reshape(-1, 2)
        inside = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
        good = st.ravel().astype(bool) & st2.ravel().astype(bool) & (fb < self.cfg.fb_threshold_px) & inside
        self.px = p1.astype(np.float32)
        self._keep(good)

    def _parallax_since_kf(self) -> float:
        if self.kf_px is None or self.kf_track_ids is None or len(self.px) == 0:
            return 0.0
        common, i_kf, i_cur = np.intersect1d(self.kf_track_ids, self.track_uid, return_indices=True)
        if len(common) < 10:
            return float("inf")
        return float(np.median(np.linalg.norm(self.px[i_cur] - self.kf_px[i_kf], axis=1)))

    def _mark_keyframe(self) -> int:
        self.kf_poses.append((self.R_cw.copy(), self.t_cw.copy()))
        self.kf_px = self.px.copy()
        self.kf_track_ids = self.track_uid.copy()
        self.frames_since_kf = 0
        return len(self.kf_poses) - 1

    def _world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Pose of the current camera in the global VO frame (session anchored + scaled)."""
        R_wc_s = self.R_cw.T
        c_s = -self.R_cw.T @ self.t_cw
        return self.anchor_R @ R_wc_s, self.anchor_c + self.session_scale * (self.anchor_R @ c_s)

    # ------------------------------------------------------------------ triangulation
    def _triangulate(self, idx: np.ndarray) -> int:
        """Triangulate tracks ``idx`` between their anchor keyframe and the current pose."""
        if len(idx) == 0:
            return 0
        cfg = self.cfg
        un_cur = self._undistort(self.px[idx])
        P2 = np.hstack([self.R_cw, self.t_cw.reshape(3, 1)])
        c2 = -self.R_cw.T @ self.t_cw
        added = 0
        for kf in np.unique(self.anchor_kf[idx]):
            sel = idx[self.anchor_kf[idx] == kf]
            sel_un_cur = un_cur[self.anchor_kf[idx] == kf]
            R1, t1 = self.kf_poses[kf]
            P1 = np.hstack([R1, t1.reshape(3, 1)])
            X = cv2.triangulatePoints(P1, P2, self.anchor_un[sel].T, sel_un_cur.T)
            X = (X[:3] / X[3]).T
            c1 = -R1.T @ t1
            z1 = (R1 @ X.T).T[:, 2] + t1[2]
            z2 = (self.R_cw @ X.T).T[:, 2] + self.t_cw[2]
            r1, r2 = X - c1, X - c2
            cosang = np.sum(r1 * r2, axis=1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
            ang_ok = cosang < np.cos(np.deg2rad(cfg.tri_min_angle_deg))
            proj1 = (R1 @ X.T).T + t1
            proj2 = (self.R_cw @ X.T).T + self.t_cw
            with np.errstate(divide="ignore", invalid="ignore"):
                e1 = np.linalg.norm(proj1[:, :2] / proj1[:, 2:3] - self.anchor_un[sel], axis=1) * self.f
                e2 = np.linalg.norm(proj2[:, :2] / proj2[:, 2:3] - sel_un_cur, axis=1) * self.f
            ok = (z1 > 0) & (z2 > 0) & ang_ok & (e1 < cfg.tri_max_reproj_px) & (e2 < cfg.tri_max_reproj_px)
            ok &= np.all(np.isfinite(X), axis=1)
            for j in np.nonzero(ok)[0]:
                lm_id = self._next_lm
                self._next_lm += 1
                self.landmarks[lm_id] = X[j]
                self.lm[sel[j]] = lm_id
                added += 1
        return added

    def _median_depth(self) -> float | None:
        ids = self.lm[self.lm >= 0]
        if len(ids) < 10:
            return None
        X = np.array([self.landmarks[i] for i in ids])
        z = (self.R_cw @ X.T).T[:, 2] + self.t_cw[2]
        z = z[z > 0]
        return float(np.median(z)) if len(z) else None

    # ------------------------------------------------------------------ main steps
    def _try_initialize(self, img: np.ndarray) -> bool:
        cfg = self.cfg
        if len(self.px) < cfg.init_min_inliers:
            return False
        un0 = self.anchor_un
        un1 = self._undistort(self.px)
        parallax = float(np.median(np.linalg.norm(un1 - un0, axis=1))) * self.f
        if parallax < cfg.init_min_parallax_px:
            return False
        E, mask = cv2.findEssentialMat(un0, un1, np.eye(3), cv2.RANSAC, 0.999, cfg.ransac_px / self.f)
        if E is None or E.shape != (3, 3):
            return False
        n_in, R, t, mask_pose = cv2.recoverPose(E, un0, un1, np.eye(3), mask=mask)
        if n_in < cfg.init_min_inliers:
            return False
        inl = mask_pose.ravel() > 0
        self.R_cw, self.t_cw = R, t.ravel() / np.linalg.norm(t)
        idx = np.nonzero(inl)[0]
        # Drop outliers of the two-view geometry before triangulating.
        keep = np.zeros(len(self.px), bool)
        keep[idx] = True
        self._keep(keep)
        added = self._triangulate(np.arange(len(self.px)))
        if added < cfg.init_min_inliers:
            # Not enough well-conditioned points (e.g. near-pure rotation): restart reference.
            self._restart_reference(img)
            return False
        # Optional scale continuity with the previous session.
        self.session_scale = 1.0
        depth = self._median_depth()
        if self.scale_ref_depth is not None and depth is not None:
            self.session_scale = self.scale_ref_depth / depth
        self.initialized = True
        self._keep(self.lm >= 0)
        self._mark_keyframe()
        self._replenish(img)
        return True

    def _restart_reference(self, img: np.ndarray) -> None:
        self.px = np.zeros((0, 2), np.float32)
        self.lm = np.zeros(0, np.int64)
        self.anchor_un = np.zeros((0, 2))
        self.anchor_kf = np.zeros(0, np.int64)
        self.track_uid = np.zeros(0, np.int64)
        self.kf_poses = [(np.eye(3), np.zeros(3))]
        self.landmarks = {}
        self.R_cw, self.t_cw = np.eye(3), np.zeros(3)
        self._add_tracks(self._detect(img, np.zeros((0, 2)), self.cfg.max_corners), 0)

    def _replenish(self, img: np.ndarray) -> None:
        kf = len(self.kf_poses) - 1
        need = self.cfg.max_corners - len(self.px)
        self._add_tracks(self._detect(img, self.px, need), kf)

    def _localize(self) -> int:
        cfg = self.cfg
        has = np.nonzero(self.lm >= 0)[0]
        if len(has) < cfg.pnp_min_inliers:
            return 0
        X = np.array([self.landmarks[i] for i in self.lm[has]])
        un = self._undistort(self.px[has])
        rvec, _ = cv2.Rodrigues(self.R_cw)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            X, un, np.eye(3), None, rvec.copy(), self.t_cw.reshape(3, 1).copy(),
            useExtrinsicGuess=True, iterationsCount=100,
            reprojectionError=cfg.pnp_reproj_px / self.f, confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or inl is None or len(inl) < cfg.pnp_min_inliers:
            return 0
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X[inl], un[inl], np.eye(3), None, rvec, tvec)
        R_new = cv2.Rodrigues(rvec)[0]
        t_new = tvec.ravel()
        # Sanity: reject implausible jumps relative to the map scale.
        depth = self._median_depth() or 1.0
        c_old = -self.R_cw.T @ self.t_cw
        c_new = -R_new.T @ t_new
        if np.linalg.norm(c_new - c_old) > 0.5 * depth:
            return 0
        self.R_cw, self.t_cw = R_new, t_new
        outl = np.ones(len(has), bool)
        outl[inl] = False
        self.lm[has[outl]] = -1  # break association of outliers
        drop = np.zeros(len(self.px), bool)
        drop[has[outl]] = True
        self._keep(~drop)
        return len(inl)

    def process(self, img: np.ndarray, R_cur_prev: np.ndarray | None = None) -> FrameResult:
        """``R_cur_prev``: optional rotation prior of the camera since the previous frame
        (bearings: f_cur = R_cur_prev f_prev), used only to initialise feature tracking."""
        cfg = self.cfg
        if self.prev_img is None:
            self._restart_reference(img)
            self.prev_img = img
            return FrameResult(False, None, None, self.session, len(self.px), 0, False, "initializing")

        self._track(img, R_cur_prev)
        self.prev_img = img

        if not self.initialized:
            if len(self.px) < cfg.init_min_inliers:
                self._restart_reference(img)
                return FrameResult(False, None, None, self.session, len(self.px), 0, False, "initializing")
            if not self._try_initialize(img):
                return FrameResult(False, None, None, self.session, len(self.px), 0, False, "initializing")
            R_wc, c_w = self._world_pose()
            self.last_good_R, self.last_good_c = R_wc, c_w
            return FrameResult(True, R_wc, c_w, self.session, len(self.px), int(np.sum(self.lm >= 0)), True, "ok")

        n_inl = self._localize()
        if n_inl == 0:
            self.lost += 1
            if self.lost >= cfg.max_lost:
                self._start_new_session(img)
            return FrameResult(False, None, None, self.session, len(self.px), 0, False, "lost")
        self.lost = 0
        self.frames_since_kf += 1

        is_kf = False
        n_lm = int(np.sum(self.lm >= 0))
        if (
            self._parallax_since_kf() > cfg.kf_parallax_px
            or n_lm < cfg.kf_min_landmarks
            or self.frames_since_kf >= cfg.kf_max_frames
        ):
            self._triangulate(np.nonzero(self.lm < 0)[0])
            self._mark_keyframe()
            self._replenish(img)
            is_kf = True
            # Keep the landmark store bounded.
            if len(self.landmarks) > 20000:
                alive = set(self.lm[self.lm >= 0].tolist())
                self.landmarks = {k: v for k, v in self.landmarks.items() if k in alive}

        R_wc, c_w = self._world_pose()
        self.last_good_R, self.last_good_c = R_wc, c_w
        md = self._median_depth()
        if md is not None:
            self.last_median_depth = md * self.session_scale
        return FrameResult(True, R_wc, c_w, self.session, len(self.px), n_inl, is_kf, "ok")

    def _start_new_session(self, img: np.ndarray) -> None:
        self._reset_session(self.last_good_R, self.last_good_c, self.last_median_depth)
        # The new session's map starts at its own identity frame, attached at the last good pose.
        self._restart_reference(img)
        self.prev_img = img
