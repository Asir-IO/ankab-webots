"""
ankab_control.py — Hierarchical locomotion & joint control algorithms.
Implements Section 3.8 (Equation 17, Listing 8, Sections 3.8.1–3.8.4) of Ankab_Final_Report:
  - Joint-level PID with first-order IIR derivative filter, conditional integration & anti-windup
  - IMU body-levelling PI controller
  - Fuzzy-logic step adaptation (terrain roughness + body tilt -> step height & speed scale)
  - Stability & foot-contact safety monitor
"""

import numpy as np
from ankab_kinematics import HIP_POSITIONS, LEGS

U_MAX = 9.9  # DYNAMIXEL XH540-W270-R stall torque (N.m), Table 5


class PID:
    """Listing 8 (Section 3.8.1): Closed-loop joint PID with IIR derivative filter,
    conditional integration (i_zone), and anti-windup at U_MAX = 9.9 N.m.
    """

    def __init__(self, kp=80.0, ki=400.0, kd=3.5, u_max=U_MAX, i_zone=np.radians(5.0), tau_d=0.01):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.u_max = u_max
        self.i_zone = i_zone
        self.tau_d = tau_d
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev_e = 0.0
        self.d = 0.0

    def update(self, e, dt):
        if dt <= 0.0:
            return 0.0
        if abs(e) < self.i_zone:  # conditional integration near target
            self.i += e * dt
        raw_d = (e - self.prev_e) / dt
        alpha = dt / (self.tau_d + dt)  # first-order IIR low-pass on derivative
        self.d += alpha * (raw_d - self.d)
        self.prev_e = e
        u = self.kp * e + self.ki * self.i + self.kd * self.d
        if abs(u) > self.u_max:  # anti-windup
            if abs(e) < self.i_zone:
                self.i -= e * dt
            u = float(np.clip(u, -self.u_max, self.u_max))
        return float(u)


class BodyLevellingPI:
    """Section 3.8.2: PI body-levelling controller using FIR-filtered IMU roll & pitch.
    Adds small vertical height offsets to downhill/uphill legs to keep chassis level.
    """

    def __init__(self, kp=0.12, ki=0.04, max_offset=0.025):
        self.kp = kp
        self.ki = ki
        self.max_offset = max_offset
        self.int_roll = 0.0
        self.int_pitch = 0.0

    def update(self, roll, pitch, dt):
        self.int_roll = float(np.clip(self.int_roll + roll * dt, -0.3, 0.3))
        self.int_pitch = float(np.clip(self.int_pitch + pitch * dt, -0.3, 0.3))

        corr_roll = self.kp * roll + self.ki * self.int_roll
        corr_pitch = self.kp * pitch + self.ki * self.int_pitch

        offsets = {}
        for leg in LEGS:
            hx, hy = HIP_POSITIONS[leg]
            # Adjust foot z inversely to tilt so chassis stays horizontal
            dz = float(np.clip(corr_pitch * hy - corr_roll * hx, -self.max_offset, self.max_offset))
            offsets[leg] = dz
        return offsets


def _tri(x, a, b, c):
    """Triangular fuzzy membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / max(b - a, 1e-9)
    return (c - x) / max(c - b, 1e-9)


def _trap_low(x, a, b):
    if x <= a:
        return 1.0
    if x >= b:
        return 0.0
    return (b - x) / max(b - a, 1e-9)


def _trap_high(x, a, b):
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (x - a) / max(b - a, 1e-9)


def fuzzy_step_adaptation(roughness, tilt_deg):
    """Section 3.8.3: Fuzzy-logic step height and walking speed adaptation.
    Inputs:
      roughness : float in [0, 1] (normalized depth-camera terrain roughness)
      tilt_deg  : float >= 0 (IMU body tilt magnitude in degrees)
    Outputs:
      (step_height_m, speed_scale) where step_height in [0.04, 0.075] m and speed_scale in [0.45, 1.0].
    """
    r = float(np.clip(roughness, 0.0, 1.0))
    t = float(max(0.0, tilt_deg))

    # Input memberships: low, medium, high
    r_low = _trap_low(r, 0.15, 0.45)
    r_med = _tri(r, 0.20, 0.50, 0.80)
    r_high = _trap_high(r, 0.55, 0.85)

    t_low = _trap_low(t, 2.0, 6.0)
    t_med = _tri(t, 3.0, 7.0, 11.0)
    t_high = _trap_high(t, 8.0, 14.0)

    # Rule base (Section 3.8.3):
    # R1: IF roughness is low AND tilt is low -> small step (0.042 m), fast speed (1.0)
    w_easy = min(r_low, t_low)
    # R2: IF roughness is high OR tilt is high -> large step (0.075 m), slow speed (0.48)
    w_hard = max(r_high, t_high)
    # R3: Medium terrain -> medium step (0.055 m), medium speed (0.75)
    w_med = max(min(r_med, 1.0 - w_hard), min(t_med, 1.0 - w_hard))

    w_sum = w_easy + w_med + w_hard
    if w_sum < 1e-6:
        return 0.050, 0.85

    step_height = (w_easy * 0.042 + w_med * 0.056 + w_hard * 0.075) / w_sum
    speed_scale = (w_easy * 1.00 + w_med * 0.75 + w_hard * 0.48) / w_sum
    return float(step_height), float(speed_scale)


def estimate_depth_roughness(depth_image, width, height):
    """Estimate normalized terrain roughness in [0, 1] from lower half of the depth camera."""
    if depth_image is None or width <= 0 or height <= 0:
        return 0.0
    arr = np.asarray(depth_image, dtype=float).reshape((height, width))
    # Inspect lower-center ground patch right ahead of Ankab
    patch = arr[int(height * 0.55) : int(height * 0.92), int(width * 0.25) : int(width * 0.75)]
    valid = patch[np.isfinite(patch) & (patch > 0.12) & (patch < 2.2)]
    if valid.size < 10:
        return 0.0
    # Smooth floor has gentle depth gradient; rubble introduces local high-frequency depth variance
    diffs = np.diff(valid)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    return float(np.clip(mad / 0.12, 0.0, 1.0))
