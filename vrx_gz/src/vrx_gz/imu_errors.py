"""Errors of an IMU with its own estimate of the orientation.

Gazebo can add noise to an IMU as well, but its sensors share one random
generator between threads: two runs with the same seed get different noise.
Here the errors depend on the seed and the simulation time only.

Angular velocity and acceleration have white noise, a constant bias with a
random sign and a slowly varying bias, with the sizes of the IMU of VRX
(wamv_gazebo/urdf/components/wamv_imu.xacro). The orientation has slowly varying
errors: a tilt about the east and the north axis and a rotation about the vertical.
"""

import math

import numpy as np

# Three axes of the gyroscope [rad/s], then three of the accelerometer [m/s^2]
WHITE = np.repeat([0.009, 0.021], 3)            # per sample
BIAS_MEAN = np.repeat([0.00075, 0.05], 3)
BIAS_STD = np.repeat([0.005, 0.0075], 3)
DRIFT_STD = np.repeat([0.00028, 0.0035], 3)
DRIFT_TIME = np.repeat([400.0, 175.0], 3)       # time constants [s]
ORIENTATION_TIME = 100.0                        # [s] (assumed)
STEPS = 1000                                    # different noise samples per second


class ImuErrors:
    """tilt, heading: standard deviations of the errors of the orientation [rad]."""

    def __init__(self, seed, tilt=0.0, heading=0.0):
        self.seed = seed
        self.sigma = np.concatenate([DRIFT_STD, [tilt, tilt, heading]])
        self.decay = np.exp(-1.0 / np.concatenate([DRIFT_TIME, 3 * [ORIENTATION_TIME]]))
        self.restart()

    def generator(self, *index):
        """Random generator for this seed and index. The text keeps it apart from
        those of other sensors."""
        return np.random.default_rng([*b'imu', self.seed, *index])

    def restart(self):
        """Go back to the time zero."""
        rng = self.generator()
        self.bias = rng.choice([-1.0, 1.0], 6) * rng.normal(BIAS_MEAN, BIAS_STD)
        self.after = self.sigma * rng.standard_normal(9)
        self.second = -1

    def at(self, t):
        """Errors at the simulation time t [s]: of angular velocity and acceleration
        (6,), and of the orientation as a small rotation in the world frame (3,) [rad]."""
        if t < self.second:
            self.restart()
        while self.second < math.floor(t):      # slow errors at the ends of each second
            self.second += 1
            rng = self.generator(self.second)
            self.before = self.after
            self.after = self.decay * self.before + (
                np.sqrt(1.0 - self.decay ** 2) * self.sigma * rng.standard_normal(9))
            self.white = WHITE * rng.standard_normal((STEPS, 6))
        part = t - self.second
        slow = (1.0 - part) * self.before + part * self.after
        return self.bias + slow[:6] + self.white[int(part * STEPS)], slow[6:]
