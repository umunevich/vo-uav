"""Visual-inertial odometry (VIO) components.

Modules
-------
- ``so3``            – rotation helpers (exp/log maps, Jacobians)
- ``euroc``          – EuRoC MAV ASL-format loader with calibration
- ``preintegration`` – on-manifold IMU preintegration between frames
- ``frontend``       – keyframe + PnP monocular VO with consistent up-to-scale map
- ``initializer``    – VINS-Mono style visual-inertial alignment (gyro bias, gravity, scale)
- ``eskf``           – loosely coupled error-state EKF (IMU prediction, VO relative-pose update)
- ``pipeline``       – runs VO-only and VIO on an EuRoC sequence
"""
