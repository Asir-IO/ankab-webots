"""
ankab_localization.py — Holonomic EKF localization and 2D Occupancy Grid SLAM.
Implements Section 3.7 (Equations 14–16, Listing 6) of Ankab_Final_Report:
  - Extended Kalman Filter (EKF) fusing holonomic leg odometry + IMU yaw + LiDAR landmarks
  - 10 cm resolution 2D Occupancy Grid Map updated via log-odds raycasting
"""

import numpy as np


def wrap_angle(angle):
    """Wrap angle to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class HolonomicEKF:
    """Section 3.7.2 (Equations 14–16, Listing 6):
    Planar state mu = [x, y, theta]^T in the mission frame (origin at entry point).
    Ankab faces +Y when theta = 0, so:
      dx_world =  v_right_step * cos(theta_mid) - v_fwd_step * sin(theta_mid)
      dy_world =  v_right_step * sin(theta_mid) + v_fwd_step * cos(theta_mid)
    (Equivalently, in standard forward-along-heading coordinates where heading phi = theta + pi/2.)
    """

    def __init__(self, init_pose=(0.0, 0.0, 0.0)):
        self.mu = np.array(init_pose, dtype=float)
        self.P = np.diag([0.02, 0.02, np.radians(2.0) ** 2])
        self.Q = np.diag([0.008**2, 0.008**2, np.radians(0.8) ** 2])
        self.R_imu = np.array([[np.radians(1.5) ** 2]])
        self.R_lm = np.diag([0.08**2, np.radians(3.0) ** 2])

    def predict(self, d_fwd, d_right, d_theta):
        """Equations (14)–(16): Holonomic motion prediction + covariance propagation."""
        x, y, th = self.mu
        th_mid = th + 0.5 * d_theta
        # Forward is +Y at th=0 -> heading vector = (-sin(th), cos(th)), right = (cos(th), sin(th))
        c, s = np.cos(th_mid), np.sin(th_mid)
        dx_w = d_right * c - d_fwd * s
        dy_w = d_right * s + d_fwd * c

        self.mu = np.array([x + dx_w, y + dy_w, wrap_angle(th + d_theta)], dtype=float)

        # Jacobian F = d(mu') / d(mu)
        F = np.array([
            [1.0, 0.0, -d_right * s - d_fwd * c],
            [0.0, 1.0,  d_right * c - d_fwd * s],
            [0.0, 0.0,  1.0],
        ], dtype=float)
        self.P = F @ self.P @ F.T + self.Q
        return self.mu.copy()

    def update_imu_yaw(self, yaw_measured):
        """Fuse absolute IMU yaw (magnetometer + gyro) to bound heading drift."""
        H = np.array([[0.0, 0.0, 1.0]])
        innov = wrap_angle(yaw_measured - self.mu[2])
        S = float((H @ self.P @ H.T + self.R_imu)[0, 0])
        K = (self.P @ H.T) / S
        self.mu = self.mu + (K[:, 0] * innov)
        self.mu[2] = wrap_angle(self.mu[2])
        self.P = (np.eye(3) - K @ H) @ self.P
        return self.mu.copy()

    def update_landmark(self, lm_xy, range_meas, bearing_meas):
        """Listing 6: EKF correction step from a LiDAR corner/landmark range & bearing."""
        dx = lm_xy[0] - self.mu[0]
        dy = lm_xy[1] - self.mu[1]
        q = dx * dx + dy * dy
        r_hat = np.sqrt(max(q, 1e-9))
        # Bearing relative to robot forward (+Y at th=0 -> heading angle = th + pi/2)
        b_hat = wrap_angle(np.arctan2(dy, dx) - (self.mu[2] + np.pi / 2.0))

        innov = np.array([range_meas - r_hat, wrap_angle(bearing_meas - b_hat)])
        H = np.array([
            [-dx / r_hat, -dy / r_hat, 0.0],
            [ dy / q,     -dx / q,    -1.0],
        ], dtype=float)
        S = H @ self.P @ H.T + self.R_lm
        K = self.P @ H.T @ np.linalg.inv(S)
        self.mu = self.mu + K @ innov
        self.mu[2] = wrap_angle(self.mu[2])
        self.P = (np.eye(3) - K @ H) @ self.P
        return self.mu.copy()


class OccupancyGridSLAM:
    """Section 3.7.3: 2D Occupancy Grid Map with 10 cm (0.10 m) cells.
    Log-odds grid:
      0.0        -> unknown
      < -0.4     -> free
      > +0.6     -> occupied
    """

    def __init__(self, size_m=18.0, resolution=0.10):
        self.resolution = float(resolution)
        self.grid_size = int(round(size_m / self.resolution))
        self.origin = -0.5 * self.grid_size * self.resolution
        self.log_odds = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.rubble_cost = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        self.l_occ = 0.85
        self.l_free = -0.35
        self.l_min = -4.0
        self.l_max = 5.0

    def world_to_grid(self, x, y):
        gx = int(np.floor((x - self.origin) / self.resolution))
        gy = int(np.floor((y - self.origin) / self.resolution))
        return gy, gx  # (row, col)

    def grid_to_world(self, row, col):
        x = self.origin + (col + 0.5) * self.resolution
        y = self.origin + (row + 0.5) * self.resolution
        return float(x), float(y)

    def in_bounds(self, row, col):
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size

    def mark_rubble(self, x, y, cost=2.0):
        """Record traversable high-cost rubble detected by depth camera / IMU tilt."""
        r, c = self.world_to_grid(x, y)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if self.in_bounds(r + dr, c + dc):
                    self.rubble_cost[r + dr, c + dc] = max(self.rubble_cost[r + dr, c + dc], cost)

    def update_from_lidar(self, pose, ranges, max_range=10.0, min_range=0.22):
        """Integrate a median-filtered 360-deg LiDAR scan into the log-odds occupancy grid."""
        x, y, th = pose
        n = len(ranges)
        if n == 0:
            return
        r0, c0 = self.world_to_grid(x, y)
        if not self.in_bounds(r0, c0):
            return

        # Subsample every 2 degrees for fast real-time raycasting
        step = max(1, n // 180)
        for i in range(0, n, step):
            dist = float(ranges[i])
            if np.isnan(dist) or dist < min_range:
                continue
            hit = np.isfinite(dist) and dist < (max_range - 0.15)
            ray_len = min(dist, max_range)

            # Webots Lidar scans clockwise from +FOV/2 to -FOV/2 around its +X (robot +Y)
            beam_rel = np.pi - (2.0 * np.pi * i / n)
            beam_world = (th + np.pi / 2.0) + beam_rel
            ex = x + ray_len * np.cos(beam_world)
            ey = y + ray_len * np.sin(beam_world)
            r1, c1 = self.world_to_grid(ex, ey)

            # Raycast free cells along beam
            n_steps = max(abs(r1 - r0), abs(c1 - c0))
            if n_steps > 0:
                rs = np.linspace(r0, r1, n_steps + 1, dtype=int)
                cs = np.linspace(c0, c1, n_steps + 1, dtype=int)
                # Mark cells strictly before hit as free
                end_idx = n_steps if hit else n_steps + 1
                for k in range(end_idx):
                    rk, ck = int(rs[k]), int(cs[k])
                    if self.in_bounds(rk, ck):
                        self.log_odds[rk, ck] = max(self.l_min, self.log_odds[rk, ck] + self.l_free)

            if hit and self.in_bounds(r1, c1):
                self.log_odds[r1, c1] = min(self.l_max, self.log_odds[r1, c1] + self.l_occ)

    def get_state_grid(self):
        """Return integer occupancy grid: -1 = unknown, 0 = free, 1 = occupied."""
        state = np.full(self.log_odds.shape, -1, dtype=np.int8)
        state[self.log_odds < -0.35] = 0
        state[self.log_odds > 0.55] = 1
        return state
