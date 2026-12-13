"""IMU pre-integration between two camera frames (Forster et al., 2017).

Conventions (EuRoC):
    - World frame W: z up, gravity g = (0, 0, -9.81) m/s^2.
    - Body frame B = IMU frame. Gyro measures the rotation rate of B in B axes [rad/s];
      the accelerometer measures the specific force f = R_WB^T (a_W - g) in B axes [m/s^2],
      i.e. about +9.81 "up" when still.
    - Timestamps are int64 nanoseconds.

Step 1 (preintegrate): sum the IMU samples between t_i and t_j into dR, dv, dp, all in the
    body frame at t_i. They do not depend on the pose, velocity or gravity at t_i.
Step 2 (predict): combine them with the world-frame state at t_i -> predicted state at t_j.
Step 3 (body_to_camera): body pose -> cam0 pose (initial guess for ICP).
"""
from dataclasses import dataclass, field

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])

__all__ = ['GRAVITY', 'skew', 'so3_exp', 'so3_log', 'make_T', 'Preintegrated',
           'imu_window', 'preintegrate', 'predict', 'body_to_camera']


# ---------------------------------------------------------------- SO(3) helpers
def skew(v):
    """3-vector -> 3x3 skew-symmetric matrix, so that skew(a) @ b == cross(a, b)."""
    x, y, z = v
    return np.array([[0.0, -z, y],
                     [z, 0.0, -x],
                     [-y, x, 0.0]])


def so3_exp(phi):
    """Rotation vector (axis * angle, rad) -> 3x3 rotation matrix (Rodrigues' formula)."""
    phi = np.asarray(phi, dtype=float)
    angle = np.linalg.norm(phi)
    K = skew(phi)
    if angle < 1e-8:                       # small angle: first-order approximation
        return np.eye(3) + K
    return (np.eye(3)
            + np.sin(angle) / angle * K
            + (1.0 - np.cos(angle)) / angle**2 * (K @ K))


def so3_log(R):
    """3x3 rotation matrix -> rotation vector (inverse of so3_exp; used later for errors)."""
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-8:
        return 0.5 * w
    return angle / (2.0 * np.sin(angle)) * w


def make_T(R, p):
    """Rotation + translation -> 4x4 homogeneous transform."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


# ---------------------------------------------------------------- step 1
@dataclass
class Preintegrated:
    """IMU motion from t_i to t_j, expressed in the body frame at t_i."""
    dR: np.ndarray = field(default_factory=lambda: np.eye(3))
    dv: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dp: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dt: float = 0.0                        # total integrated time [s]

    def integrate(self, gyro, acc, dt):
        """Add one bias-corrected IMU sample, held constant for dt seconds."""
        a_i = self.dR @ acc                                     # reading -> body-at-t_i axes
        self.dp = self.dp + self.dv * dt + 0.5 * a_i * dt**2    # uses the OLD dv and dR
        self.dv = self.dv + a_i * dt
        self.dR = self.dR @ so3_exp(gyro * dt)                  # add this step's small rotation
        self.dt += dt


def imu_window(t_imu, gyro, acc, t_start, t_end):
    """IMU samples covering [t_start, t_end] (ns) and how long each one is held [s].

    Each sample is held until the next one (zero-order hold). The first and last intervals
    are clipped to the window, so camera timestamps need not coincide with IMU timestamps.

    Returns (dts [s], gyro, acc) with len(dts) == len(gyro) == len(acc).
    """
    if t_end <= t_start:
        raise ValueError('t_end must be after t_start')
    k0 = np.searchsorted(t_imu, t_start, side='right') - 1     # last sample at/before t_start
    k1 = np.searchsorted(t_imu, t_end, side='left')            # first sample at/after t_end
    if k0 < 0 or k1 >= len(t_imu):
        raise ValueError('IMU data does not cover the requested window')
    times = t_imu[k0:k1 + 1].astype(np.int64)
    times[0], times[-1] = t_start, t_end
    dts = np.diff(times) * 1e-9
    keep = dts > 0
    return dts[keep], gyro[k0:k1][keep], acc[k0:k1][keep]


def preintegrate(t_imu, gyro, acc, t_start, t_end, bg=np.zeros(3), ba=np.zeros(3)):
    """Pre-integrate all IMU samples between two camera timestamps, removing the biases.

    Args:
        t_imu: (N,) int64 ns.  gyro, acc: (N, 3) raw readings in the body frame.
        t_start, t_end: camera timestamps (ns) of frame i and frame j.
        bg, ba: gyro and accelerometer biases.
    """
    pim = Preintegrated()
    for dt, w, a in zip(*imu_window(t_imu, gyro, acc, t_start, t_end)):
        pim.integrate(w - bg, a - ba, dt)
    return pim


# ---------------------------------------------------------------- step 2
def predict(R_i, v_i, p_i, pim, g=GRAVITY):
    """World-frame state at t_i + pre-integrated IMU -> predicted state at t_j."""
    T = pim.dt
    R_j = R_i @ pim.dR
    v_j = v_i + g * T + R_i @ pim.dv
    p_j = p_i + v_i * T + 0.5 * g * T**2 + R_i @ pim.dp
    return R_j, v_j, p_j


# ---------------------------------------------------------------- step 3
def body_to_camera(R_wb, p_wb, T_B_c):
    """Body pose in the world + camera->body extrinsics (sensor.yaml T_BS) -> 4x4 T_world_cam."""
    return make_T(R_wb, p_wb) @ T_B_c
