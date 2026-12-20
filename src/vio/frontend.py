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
5. **Relocalisation** (optional, ``reloc_enabled``) – while a new session runs, ORB
   descriptors of the lost session's landmarks are matched against the current frame
   (PnP-RANSAC); on success the old session continues with its map and scale.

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
    # Parallax thresholds above are angles in disguise. If set, they are meant at this focal length
    # and rescaled to the camera's (x f / parallax_ref_focal_px); None keeps raw pixels (EuRoC).
    parallax_ref_focal_px: float | None = None
    kf_min_landmarks: int = 120
    kf_max_frames: int = 15
    tri_min_angle_deg: float = 1.0
    tri_max_reproj_px: float = 2.0
    max_lost: int = 3
    fisheye_max_angle_deg: float = 75.0   # equidistant model only; see MonoVO._valid_mask
    # Relocalisation: after a tracking loss a new session starts as usual, and for up to
    # reloc_max_frames the frontend also tries to localise against the lost session's map (ORB
    # descriptors of its landmarks, PnP). On success the old session continues (same session id,
    # same scale) and the new one is abandoned.
    reloc_enabled: bool = False
    reloc_max_frames: int = 60           # 3 s at 20 Hz
    reloc_every: int = 2                 # attempt every N frames
    reloc_max_maps: int = 1              # maps of the most recent lost sessions kept for relocalisation
    reloc_min_inliers: int = 30
    reloc_reproj_px: float = 3.0
    reloc_ratio: float = 0.8
    reloc_max_jump_depths: float = 2.0   # max distance from the last good pose, in median depths
    reloc_map_size: int = 6000           # landmarks with descriptors kept for relocalisation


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
    def __init__(self, K: np.ndarray, dist: np.ndarray | None, cfg: FrontendConfig | None = None,
                 model: str = "radtan"):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.zeros(4) if dist is None else np.asarray(dist, dtype=np.float64)
        if model not in ("radtan", "equidistant"):
            raise ValueError(f"unknown camera model {model}")
        self.model = model
        self._valid: np.ndarray | None = None   # fisheye: pixels whose ray is within fisheye_max_angle
        self.cfg = cfg or FrontendConfig()
        ref = self.cfg.parallax_ref_focal_px
        self._par_k = 1.0 if ref is None else float(0.5 * (self.K[0, 0] + self.K[1, 1])) / ref
        self.f = float(0.5 * (self.K[0, 0] + self.K[1, 1]))
        self.lk_params = dict(
            winSize=(self.cfg.lk_win, self.cfg.lk_win),
            maxLevel=self.cfg.lk_levels,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.session = -1
        self._next_session = 0
        self._next_lm = 0
        self._reset_session(anchor_R=np.eye(3), anchor_c=np.zeros(3), scale_ref_depth=None)
        self.last_good_R = np.eye(3)
        self.last_good_c = np.zeros(3)
        self.last_median_depth: float | None = None
        # Single pyramid level: map descriptors are computed at the tracked corners at level 0.
        self.orb = cv2.ORB_create(nfeatures=1500, nlevels=1, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reloc_maps: list[dict] = []    # saved states of lost sessions (newest last)
        self._reloc_tick = 0
        self.n_reloc = 0
        self.reloc_failures: dict[str, int] = {}

    # ------------------------------------------------------------------ helpers
    def _reset_session(self, anchor_R, anchor_c, scale_ref_depth):
        self.session = self._next_session      # ids are never reused (relocalisation goes back)
        self._next_session += 1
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
        self.lm_desc: dict[int, np.ndarray] = {}     # landmark id -> latest ORB descriptor

    def _undistort(self, px: np.ndarray) -> np.ndarray:
        if len(px) == 0:
            return np.zeros((0, 2))
        pts = px.reshape(-1, 1, 2).astype(np.float64)
        if self.model == "equidistant":
            return cv2.fisheye.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)
        return cv2.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)

    def _project(self, f: np.ndarray) -> np.ndarray:
        """Camera-frame rays (z > 0) to pixels through the distortion model."""
        if self.model == "equidistant":
            out, _ = cv2.fisheye.projectPoints(f.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        else:
            out, _ = cv2.projectPoints(f, np.zeros(3), np.zeros(3), self.K, self.dist)
        return out.reshape(-1, 2)

    def _valid_mask(self, shape) -> np.ndarray | None:
        """Fisheye only: 255 where the viewing ray is within ``fisheye_max_angle_deg`` of the
        optical axis. Normalised coordinates tan(theta) explode towards 90 deg, so features
        further out are neither detected nor kept."""
        if self.model != "equidistant":
            return None
        if self._valid is None or self._valid.shape != shape:
            h, w = shape
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
            # equidistant: r = f * theta_d, theta_d = theta (1 + k1 theta^2 + ...) ~ theta
            r = np.hypot((xs - self.K[0, 2]) / self.K[0, 0], (ys - self.K[1, 2]) / self.K[1, 1])
            self._valid = np.where(r < np.deg2rad(self.cfg.fisheye_max_angle_deg), 255, 0).astype(np.uint8)
        return self._valid

    def _detect(self, img: np.ndarray, existing: np.ndarray, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 2), np.float32)
        valid = self._valid_mask(img.shape)
        mask = np.full(img.shape, 255, np.uint8) if valid is None else valid.copy()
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
            out[front] = self._project(f[front])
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
        valid = self._valid_mask(img.shape)
        if valid is not None:
            xi = np.clip(p1[:, 0].astype(int), 0, w - 1)
            yi = np.clip(p1[:, 1].astype(int), 0, h - 1)
            inside &= valid[yi, xi] > 0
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

    def _store_descriptors(self, img: np.ndarray) -> None:
        """ORB descriptors of the tracked landmarks at a keyframe, for relocalisation."""
        has = np.nonzero(self.lm >= 0)[0]
        if len(has) == 0:
            return
        kps = [cv2.KeyPoint(float(self.px[j, 0]), float(self.px[j, 1]), 31.0, 0.0, 0, 0, int(j)) for j in has]
        kps, desc = self.orb.compute(img, kps)
        if desc is None:
            return
        for kp, d in zip(kps, desc):
            lm_id = int(self.lm[kp.class_id])
            self.lm_desc.pop(lm_id, None)            # re-insert: dict order = recency
            self.lm_desc[lm_id] = d
        while len(self.lm_desc) > self.cfg.reloc_map_size:
            self.lm_desc.pop(next(iter(self.lm_desc)))

    def _mark_keyframe(self, img: np.ndarray | None = None) -> int:
        if img is not None and self.cfg.reloc_enabled:
            self._store_descriptors(img)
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
        if parallax < cfg.init_min_parallax_px * self._par_k:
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
        self._mark_keyframe(img)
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

    def _try_relocalize(self, img: np.ndarray) -> bool:
        """Localise ``img`` against the saved maps (newest first); on success continue that session."""
        kps = self.orb.detect(img, self._valid_mask(img.shape))
        for kp in kps:
            kp.angle = 0.0      # upright descriptors, like the map's (roll changes little over a loss)
        kps, desc = self.orb.compute(img, kps)
        if desc is None or len(kps) < self.cfg.reloc_min_inliers:
            return self._reloc_fail("few_kps")
        for rl in reversed(list(self.reloc_maps)):
            if self._relocalize_in(img, kps, desc, rl):
                return True
        return False

    def _snapshot(self) -> dict | None:
        if not (self.cfg.reloc_enabled and self.initialized and len(self.lm_desc) >= self.cfg.reloc_min_inliers):
            return None
        return dict(session=self.session, landmarks=self.landmarks, lm_desc=self.lm_desc,
                    kf_poses=self.kf_poses, anchor_R=self.anchor_R, anchor_c=self.anchor_c,
                    session_scale=self.session_scale, scale_ref_depth=self.scale_ref_depth,
                    R_cw=self.R_cw.copy(), t_cw=self.t_cw.copy(),
                    depth=self._median_depth() or 1.0, age=0)

    def _relocalize_in(self, img, kps, desc, rl: dict) -> bool:
        cfg = self.cfg
        ids = np.array([i for i in rl["lm_desc"] if i in rl["landmarks"]], np.int64)
        if len(ids) < cfg.reloc_min_inliers:
            return self._reloc_fail("few_map")
        map_desc = np.array([rl["lm_desc"][i] for i in ids])
        pairs = self.matcher.knnMatch(desc, map_desc, k=2)
        q, t = [], []
        for m in pairs:
            if len(m) == 2 and m[0].distance < cfg.reloc_ratio * m[1].distance and m[0].distance < 64:
                q.append(m[0].queryIdx)
                t.append(m[0].trainIdx)
        if len(q) < cfg.reloc_min_inliers:
            return self._reloc_fail("few_matches")
        # one map point per image point and vice versa (keep the first)
        t_arr = np.array(t)
        _, first = np.unique(t_arr, return_index=True)
        q = np.array(q)[first]
        lm_ids = ids[t_arr[first]]
        px = np.array([kps[k].pt for k in q], np.float32)
        X = np.array([rl["landmarks"][i] for i in lm_ids])
        un = self._undistort(px)
        rvec0, _ = cv2.Rodrigues(rl["R_cw"])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            X, un, np.eye(3), None, rvec0.copy(), rl["t_cw"].reshape(3, 1).copy(),
            useExtrinsicGuess=True, iterationsCount=300,
            reprojectionError=cfg.reloc_reproj_px / self.f, confidence=0.999,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or inl is None or len(inl) < cfg.reloc_min_inliers:
            return self._reloc_fail("pnp")
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X[inl], un[inl], np.eye(3), None, rvec, tvec)
        R_cw, t_cw = cv2.Rodrigues(rvec)[0], tvec.ravel()
        # Plausibility: the camera cannot have jumped far from where tracking was lost.
        c_old = -rl["R_cw"].T @ rl["t_cw"]
        c_new = -R_cw.T @ t_cw
        if np.linalg.norm(c_new - c_old) > cfg.reloc_max_jump_depths * rl["depth"]:
            return self._reloc_fail("jump")
        z = (R_cw @ X[inl].T).T[:, 2] + t_cw[2]
        if np.mean(z > 0) < 0.95:
            return self._reloc_fail("cheirality")
        # Continue the old session from this pose; the inlier matches become its tracks. The session
        # being abandoned is kept as a map in its turn.
        self.reloc_maps = [m for m in self.reloc_maps if m is not rl]   # by identity (dicts hold arrays)
        snap = self._snapshot()
        if snap is not None:
            self.reloc_maps.append(snap)
            self.reloc_maps = self.reloc_maps[-cfg.reloc_max_maps:]
        self.session = rl["session"]
        self.landmarks, self.lm_desc, self.kf_poses = rl["landmarks"], rl["lm_desc"], rl["kf_poses"]
        self.anchor_R, self.anchor_c = rl["anchor_R"], rl["anchor_c"]
        self.session_scale, self.scale_ref_depth = rl["session_scale"], rl["scale_ref_depth"]
        self.R_cw, self.t_cw = R_cw, t_cw
        self.px = np.zeros((0, 2), np.float32)
        self.lm = np.zeros(0, np.int64)
        self.anchor_un = np.zeros((0, 2))
        self.anchor_kf = np.zeros(0, np.int64)
        self.track_uid = np.zeros(0, np.int64)
        kf = self._mark_keyframe()
        self._add_tracks(px[inl], kf)
        self.lm[-len(inl):] = lm_ids[inl]
        self.kf_px = self.px.copy()
        self.kf_track_ids = self.track_uid.copy()
        self._replenish(img)
        self.initialized = True
        self.lost = 0
        self.n_reloc += 1
        return True

    def _reloc_fail(self, reason: str) -> bool:
        self.reloc_failures[reason] = self.reloc_failures.get(reason, 0) + 1
        return False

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

        if self.reloc_maps:
            # Runs alongside the new session (which initialises and tracks as usual): if a lost
            # session's map is recognised again, drop the new session and continue the old one.
            for rl in self.reloc_maps:
                rl["age"] += 1
            self.reloc_maps = [rl for rl in self.reloc_maps if rl["age"] <= cfg.reloc_max_frames]
            self._reloc_tick += 1
            if self.reloc_maps and self._reloc_tick % cfg.reloc_every == 0 and self._try_relocalize(img):
                R_wc, c_w = self._world_pose()
                self.last_good_R, self.last_good_c = R_wc, c_w
                return FrameResult(True, R_wc, c_w, self.session, len(self.px), int(np.sum(self.lm >= 0)),
                                   True, "relocalized")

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
            self._parallax_since_kf() > cfg.kf_parallax_px * self._par_k
            or n_lm < cfg.kf_min_landmarks
            or self.frames_since_kf >= cfg.kf_max_frames
        ):
            self._triangulate(np.nonzero(self.lm < 0)[0])
            self._mark_keyframe(img)
            self._replenish(img)
            is_kf = True
            # Keep the landmark store bounded.
            if len(self.landmarks) > 20000:
                alive = set(self.lm[self.lm >= 0].tolist())
                alive |= set(self.lm_desc)
                self.landmarks = {k: v for k, v in self.landmarks.items() if k in alive}

        R_wc, c_w = self._world_pose()
        self.last_good_R, self.last_good_c = R_wc, c_w
        md = self._median_depth()
        if md is not None:
            self.last_median_depth = md * self.session_scale
        return FrameResult(True, R_wc, c_w, self.session, len(self.px), n_inl, is_kf, "ok")

    def _start_new_session(self, img: np.ndarray) -> None:
        snap = self._snapshot()
        if snap is not None:
            self.reloc_maps.append(snap)
            self.reloc_maps = self.reloc_maps[-self.cfg.reloc_max_maps:]
        self._reset_session(self.last_good_R, self.last_good_c, self.last_median_depth)
        # The new session's map starts at its own identity frame, attached at the last good pose.
        self._restart_reference(img)
        self.prev_img = img
