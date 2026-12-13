"""Error-state Kalman filter: IMU prediction + ICP pose correction.

Tracks the body's orientation R, velocity v, position p and the two IMU biases bg, ba, together with
the covariance P of their errors (how uncertain each one is and how the errors are linked).

    predict_to(): move the state forward with the IMU; P grows.
    distance2():  how far an ICP pose is from the prediction, relative to the current uncertainty (gate).
    update():     move the state towards the ICP pose; P shrinks. Velocity and biases are corrected too,
                  because P knows how their errors lead to position and orientation errors.

Error order in P (15 values): position, velocity, orientation (body frame), gyro bias, accelerometer bias.
Same conventions as preintegration.py (world z up, body = IMU frame, int64 ns timestamps).
"""
import numpy as np

from .preintegration import GRAVITY, imu_window, skew, so3_exp, so3_log

__all__ = ['ImuKalmanFilter']

POS, VEL, ROT, BG, BA = (slice(k, k + 3) for k in range(0, 15, 3))


class ImuKalmanFilter:
    def __init__(self, t, R, v, p, bg, ba, icp_pos=0.02, icp_rot_deg=2.0,
                 gyro_noise=1e-3, acc_noise=2e-2, gyro_bias_walk=2e-5, acc_bias_walk=3e-3,
                 init_pos=0.01, init_vel=0.05, init_rot_deg=1.0, init_bg=1e-3, init_ba=0.05):
        """t: timestamp [ns] of the start state R, v, p, bg, ba.

        icp_pos [m], icp_rot_deg:     how noisy one ICP pose is (per axis). Larger = trust the IMU more.
        gyro_noise, acc_noise:        IMU noise densities [rad/s/sqrt(Hz)], [m/s^2/sqrt(Hz)]. Higher than the
                                      data sheet, to cover vibration and scale errors.
        gyro_bias_walk, acc_bias_walk: how fast the biases may change.
        init_*:                       uncertainty of the start state.
        """
        self.t = int(t)
        self.R, self.v, self.p, self.bg, self.ba = (np.array(x, dtype=float) for x in (R, v, p, bg, ba))
        std = [init_pos, init_vel, np.radians(init_rot_deg), init_bg, init_ba]
        self.P = np.diag(np.repeat(np.square(std), 3))
        self.q = np.repeat(np.square([0.0, acc_noise, gyro_noise, gyro_bias_walk, acc_bias_walk]), 3)
        self.N = np.diag(np.repeat(np.square([icp_pos, np.radians(icp_rot_deg)]), 3))
        self.H = np.zeros((6, 15))
        self.H[:3, POS] = self.H[3:, ROT] = np.eye(3)

    def predict_to(self, t_imu, gyro, acc, t):
        """Move the state forward to timestamp t [ns] with the raw IMU samples in between."""
        for dt, w, a in zip(*imu_window(t_imu, gyro, acc, self.t, t)):
            w, a = w - self.bg, a - self.ba
            F = np.eye(15)
            F[POS, VEL] = np.eye(3) * dt
            F[VEL, ROT] = -self.R @ skew(a) * dt          # a wrong tilt leaves gravity in the acceleration
            F[VEL, BA] = -self.R * dt
            F[ROT, ROT] = so3_exp(-w * dt)
            F[ROT, BG] = -np.eye(3) * dt
            self.P = F @ self.P @ F.T + np.diag(self.q * dt)

            a_w = self.R @ a + GRAVITY
            self.p = self.p + self.v * dt + 0.5 * a_w * dt**2
            self.v = self.v + a_w * dt
            self.R = self.R @ so3_exp(w * dt)
        self.t = int(t)

    def _residual(self, R_icp, p_icp):
        return np.concatenate([p_icp - self.p, so3_log(self.R.T @ R_icp)])

    def distance2(self, R_icp, p_icp):
        """Squared Mahalanobis distance of an ICP body pose (6 degrees of freedom: 99.9 % are below 22.5)."""
        r = self._residual(R_icp, p_icp)
        return float(r @ np.linalg.solve(self.H @ self.P @ self.H.T + self.N, r))

    def update(self, R_icp, p_icp):
        """Correct the state with an ICP body pose."""
        S = self.H @ self.P @ self.H.T + self.N
        K = np.linalg.solve(S, self.H @ self.P).T
        dx = K @ self._residual(R_icp, p_icp)
        self.p = self.p + dx[POS]
        self.v = self.v + dx[VEL]
        self.R = self.R @ so3_exp(dx[ROT])
        self.bg = self.bg + dx[BG]
        self.ba = self.ba + dx[BA]
        A = np.eye(15) - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.N @ K.T      # Joseph form: stays symmetric and positive
