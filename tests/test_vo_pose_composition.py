"""Regression test: legacy VO must chain recoverPose output into a correct camera trajectory."""

import cv2
import numpy as np

from src.vo import VisualOdometry


def _project(K, P):
    p = (K @ P.T).T
    return p[:, :2] / p[:, 2:]


def test_compose_pose_matches_true_camera_motion():
    rng = np.random.default_rng(0)
    K = np.array([[458.0, 0, 367.0], [0, 457.0, 248.0], [0, 0, 1]])
    X = rng.uniform([-3, -2, 4], [3, 2, 10], (300, 3))  # points in camera-1 frame

    R_c1c2 = cv2.Rodrigues(np.array([0.0, np.deg2rad(5.0), 0.0]))[0]  # cam2 orientation in cam1
    c2 = np.array([0.5, 0.0, 0.1])  # cam2 centre in cam1
    X2 = (R_c1c2.T @ (X - c2).T).T

    E, _ = cv2.findEssentialMat(_project(K, X), _project(K, X2), K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, _ = cv2.recoverPose(E, _project(K, X), _project(K, X2), K)

    scale = np.linalg.norm(c2)  # recoverPose returns a unit translation
    new_R, new_c = VisualOdometry._compose_pose(np.eye(3), np.zeros((3, 1)), R, t * scale)

    np.testing.assert_allclose(new_c.ravel(), c2, atol=1e-3)
    np.testing.assert_allclose(new_R, R_c1c2, atol=1e-3)
