"""
ankab_kinematics.py — Clean analytical FK/IK and snappy holonomic tripod gait
for the Webots Ankab 18-DOF hexapod robot.
"""

import numpy as np

# Webots Ankab link lengths (meters) matching worlds/sar_indoor.wbt
L1 = 0.10  # Coxa (J1 -> J2)
L2 = 0.17  # Femur (J2 -> J3)
L3 = 0.13  # Tibia (J3 -> foot tip)

Q_LIMITS_REPORT = np.array([
    [-np.radians(65.0),  np.radians(65.0)],
    [-np.radians(90.0),  np.radians(90.0)],
    [-np.radians(150.0), np.radians(0.0)],
])

LEGS = ("MR", "FR", "FL", "ML", "HL", "HR")
TRIPOD_A = ("FL", "MR", "HL")
TRIPOD_B = ("FR", "ML", "HR")

HIP_POSITIONS = {
    "MR": np.array([ 0.20,  0.0000]),
    "FR": np.array([ 0.10,  0.1732]),
    "FL": np.array([-0.10,  0.1732]),
    "ML": np.array([-0.20,  0.0000]),
    "HL": np.array([-0.10, -0.1732]),
    "HR": np.array([ 0.10, -0.1732]),
}

HIP_ANGLES = {
    "MR":  0.0,
    "FR":  np.pi / 3.0,
    "FL":  2.0 * np.pi / 3.0,
    "ML":  np.pi,
    "HL": -2.0 * np.pi / 3.0,
    "HR": -np.pi / 3.0,
}


def report_to_webots_angles(q_report):
    """Webots J2 & J3 have axis (0, 1, 0), so positive pitches downward."""
    return np.array([q_report[0], -q_report[1], -q_report[2]], dtype=float)


def forward_kinematics(q1, q2, q3):
    r = L1 + L2 * np.cos(q2) + L3 * np.cos(q2 + q3)
    return np.array([r * np.cos(q1), r * np.sin(q1), L2 * np.sin(q2) + L3 * np.sin(q2 + q3)], dtype=float)


def inverse_kinematics(x, y, z, knee_down=True):
    q1 = np.arctan2(y, x)
    rho = np.hypot(x, y) - L1
    D = (rho**2 + z**2 - L2**2 - L3**2) / (2.0 * L2 * L3)
    D = float(np.clip(D, -1.0, 1.0))
    q3 = -np.arccos(D) if knee_down else np.arccos(D)
    q2 = np.arctan2(z, rho) - np.arctan2(L3 * np.sin(q3), L2 + L3 * np.cos(q3))
    q = np.array([q1, q2, q3], dtype=float)
    return np.clip(q, Q_LIMITS_REPORT[:, 0], Q_LIMITS_REPORT[:, 1])


# Strong standing posture: body ~14 cm off ground, plenty of upward swing clearance
NOMINAL_FOOT = forward_kinematics(0.0, 0.18, -np.pi / 2.0)


def leg_to_body_xy(leg, foot_leg):
    a = HIP_ANGLES[leg]
    ca, sa = np.cos(a), np.sin(a)
    return np.array([
        HIP_POSITIONS[leg][0] + ca * foot_leg[0] - sa * foot_leg[1],
        HIP_POSITIONS[leg][1] + sa * foot_leg[0] + ca * foot_leg[1],
    ], dtype=float)


def compute_tripod_joints(phase, v_fwd, v_right, omega, gait_period=0.55, lift=0.065, max_stroke=0.10):
    """Compute Webots joint targets for all 6 legs in a fast, high-clearance holonomic tripod gait.

    Parameters
    ----------
    phase : float in [0, 1)
    v_fwd : float (m/s along robot +Y)
    v_right : float (m/s along robot +X)
    omega : float (rad/s around +Z, positive = turn left)
    """
    half_T = 0.5 * gait_period
    dx_body = v_right * half_T
    dy_body = v_fwd * half_T
    dtheta = omega * half_T

    joint_targets = {}
    for leg in LEGS:
        a = HIP_ANGLES[leg]
        ca, sa = np.cos(a), np.sin(a)

        p_body = leg_to_body_xy(leg, NOMINAL_FOOT)
        swing_bx = dx_body - dtheta * p_body[1]
        swing_by = dy_body + dtheta * p_body[0]

        sx_leg =  ca * swing_bx + sa * swing_by
        sy_leg = -sa * swing_bx + ca * swing_by

        mag = np.hypot(sx_leg, sy_leg)
        if mag > max_stroke:
            scale = max_stroke / mag
            sx_leg *= scale
            sy_leg *= scale

        leg_phase = phase if leg in TRIPOD_A else (phase + 0.5) % 1.0
        moving = mag > 1e-4

        if leg_phase < 0.5:  # SWING (high clearance half-sine arc)
            s = leg_phase / 0.5
            fx = NOMINAL_FOOT[0] + (-0.5 + s) * sx_leg
            fy = NOMINAL_FOOT[1] + (-0.5 + s) * sy_leg
            fz = NOMINAL_FOOT[2] + (lift * np.sin(np.pi * s) if moving else 0.0)
        else:  # STANCE (firm ground push)
            s = (leg_phase - 0.5) / 0.5
            fx = NOMINAL_FOOT[0] + (0.5 - s) * sx_leg
            fy = NOMINAL_FOOT[1] + (0.5 - s) * sy_leg
            fz = NOMINAL_FOOT[2]

        q_rep = inverse_kinematics(fx, fy, fz, knee_down=True)
        joint_targets[leg] = report_to_webots_angles(q_rep)

    return joint_targets
