"""
ankab_kinematics.py — Leg FK/IK, holonomic tripod gait, and static stability margin.
Implements Section 3.2 (Equations 1–7, Listings 1–3) of Ankab_Final_Report,
aligned to the Webots Ankab hexapod geometry and joint sign conventions.
"""

import numpy as np

# Webots Ankab link lengths (meters) matching worlds/sar_indoor.wbt
L1 = 0.10  # Coxa (J1 -> J2)
L2 = 0.17  # Femur (J2 -> J3)
L3 = 0.13  # Tibia (J3 -> foot tip)

# Joint limits in report convention [q1 (yaw), q2 (femur elev), q3 (tibia rel)]
Q_LIMITS_REPORT = np.array([
    [-np.radians(60.0),  np.radians(60.0)],
    [-np.radians(90.0),  np.radians(90.0)],
    [-np.radians(150.0), np.radians(0.0)],
])

# Six legs in Webots body frame (+Y forward, +X right, +Z up)
LEGS = ("MR", "FR", "FL", "ML", "HL", "HR")

# Report Figure 1 tripod groups: Tripod A = (L1, R2, L3), Tripod B = (R1, L2, R3)
TRIPOD_A = ("FL", "MR", "HL")
TRIPOD_B = ("FR", "ML", "HR")

# Body-to-hip mount positions (x, y) in meters
HIP_POSITIONS = {
    "MR": np.array([ 0.20,  0.0000]),
    "FR": np.array([ 0.10,  0.1732]),
    "FL": np.array([-0.10,  0.1732]),
    "ML": np.array([-0.20,  0.0000]),
    "HL": np.array([-0.10, -0.1732]),
    "HR": np.array([ 0.10, -0.1732]),
}

# Hip mount yaw angles (radians) in Webots body frame
HIP_ANGLES = {
    "MR":  0.0,
    "FR":  np.pi / 3.0,
    "FL":  2.0 * np.pi / 3.0,
    "ML":  np.pi,
    "HL": -2.0 * np.pi / 3.0,
    "HR": -np.pi / 3.0,
}


def report_to_webots_angles(q_report):
    """Convert report joint angles (q1 yaw, q2 up+, q3 down-) to Webots HingeJoint angles.
    In Webots Ankab, J2 and J3 have axis (0, 1, 0), so positive rotation pitches downward.
    """
    return np.array([q_report[0], -q_report[1], -q_report[2]], dtype=float)


def webots_to_report_angles(q_webots):
    """Convert Webots HingeJoint angles back to report joint angle convention."""
    return np.array([q_webots[0], -q_webots[1], -q_webots[2]], dtype=float)


def forward_kinematics(q1, q2, q3):
    """Equations (1)–(3): Report joint angles -> foot position (x, y, z) in leg frame."""
    r = L1 + L2 * np.cos(q2) + L3 * np.cos(q2 + q3)
    x = r * np.cos(q1)
    y = r * np.sin(q1)
    z = L2 * np.sin(q2) + L3 * np.sin(q2 + q3)
    return np.array([x, y, z], dtype=float)


def inverse_kinematics(x, y, z, knee_down=True):
    """Equations (4)–(7), Listing 1: Foot position (x, y, z) -> report joint angles [q1, q2, q3]."""
    q1 = np.arctan2(y, x)
    rho = np.hypot(x, y) - L1
    D = (rho**2 + z**2 - L2**2 - L3**2) / (2.0 * L2 * L3)
    if abs(D) > 1.0:
        # Clamp tiny numerical overshoot, reject genuine out-of-workspace targets
        if abs(D) <= 1.0 + 1e-9:
            D = np.clip(D, -1.0, 1.0)
        else:
            raise ValueError(f"Target ({x:.3f}, {y:.3f}, {z:.3f}) outside leg workspace (|D|={abs(D):.3f})")
    q3 = -np.arccos(D) if knee_down else np.arccos(D)
    q2 = np.arctan2(z, rho) - np.arctan2(L3 * np.sin(q3), L2 + L3 * np.cos(q3))
    q = np.array([q1, q2, q3], dtype=float)
    if np.any(q < Q_LIMITS_REPORT[:, 0] - 1e-6) or np.any(q > Q_LIMITS_REPORT[:, 1] + 1e-6):
        raise ValueError(f"IK solution {np.degrees(q)} deg violates joint limits")
    return np.clip(q, Q_LIMITS_REPORT[:, 0], Q_LIMITS_REPORT[:, 1])


# Nominal standing foot target in leg frame (matches Webots initial pose q2_w=-0.20, q3_w=pi/2)
NOMINAL_FOOT = forward_kinematics(0.0, 0.20, -np.pi / 2.0)


def leg_to_body_xy(leg, foot_leg):
    """Transform a foot position from leg frame into body planar (x, y) coordinates."""
    a = HIP_ANGLES[leg]
    ca, sa = np.cos(a), np.sin(a)
    fx_b = HIP_POSITIONS[leg][0] + ca * foot_leg[0] - sa * foot_leg[1]
    fy_b = HIP_POSITIONS[leg][1] + sa * foot_leg[0] + ca * foot_leg[1]
    return np.array([fx_b, fy_b], dtype=float)


def stability_margin(cog_xy, support_xy):
    """Listing 3 (Section 3.2.4): Smallest signed distance from CoG projection to
    the edges of the support polygon. Positive = statically stable, negative = will tip.
    """
    pts = np.asarray(support_xy, dtype=float)
    if len(pts) < 3:
        return -1.0
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    pts = pts[order]
    margins = []
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        edge = b - a
        norm_e = np.linalg.norm(edge)
        if norm_e < 1e-9:
            continue
        normal = np.array([edge[1], -edge[0]]) / norm_e
        if np.dot(normal, c - a) < 0:
            normal = -normal  # inward normal
        margins.append(np.dot(normal, np.asarray(cog_xy) - a))
    return float(min(margins)) if margins else -1.0


def compute_holonomic_tripod_targets(
    phase,
    v_fwd,
    v_right,
    omega,
    gait_period=1.0,
    lift=0.05,
    stance_widen=0.0,
    z_offsets=None,
    max_stroke=0.08,
):
    """Holonomic tripod gait generator (Sections 3.2.3 & 3.2.5, Listing 2).
    Computes target foot positions in each leg frame and corresponding Webots joint angles.

    Parameters
    ----------
    phase : float in [0, 1)
        Normalized gait phase. Tripod A swings on [0, 0.5), Tripod B on [0.5, 1.0).
    v_fwd : float
        Desired forward speed along +Y (m/s).
    v_right : float
        Desired sideways speed along +X (m/s).
    omega : float
        Desired yaw rate around +Z (rad/s, positive = counter-clockwise / turn left).
    gait_period : float
        Duration of one full gait cycle (s).
    lift : float
        Swing foot clearance height (m), adapted by fuzzy logic.
    stance_widen : float
        Extra radial stance widening (m) used during recovery (Section 3.8.4).
    z_offsets : dict[str, float] or None
        Per-leg vertical offset (m) from IMU body-levelling PI controller.
    """
    half_T = 0.5 * gait_period
    dx_body = v_right * half_T
    dy_body = v_fwd * half_T
    dtheta = omega * half_T

    foot_targets_leg = {}
    joint_targets_webots = {}
    stance_feet_body = []

    for leg in LEGS:
        a = HIP_ANGLES[leg]
        ca, sa = np.cos(a), np.sin(a)

        # Leg neutral foot in leg frame (with optional stance widening)
        neutral = NOMINAL_FOOT.copy()
        neutral[0] += stance_widen
        if z_offsets and leg in z_offsets:
            neutral[2] += z_offsets[leg]

        # Neutral foot in body frame for rotational velocity lever arm
        p_body = leg_to_body_xy(leg, neutral)

        # Stance foot must move opposite to desired body motion (dx_body, dy_body, dtheta)
        # Body point velocity from +dtheta is (-dtheta * p_y, +dtheta * p_x)
        # So swing displacement (from back of stroke to front of stroke) equals body motion:
        swing_bx = dx_body - dtheta * p_body[1]
        swing_by = dy_body + dtheta * p_body[0]

        # Transform swing vector into leg frame (rotate by -a)
        sx_leg =  ca * swing_bx + sa * swing_by
        sy_leg = -sa * swing_bx + ca * swing_by

        # Clamp stroke magnitude so leg stays comfortably inside workspace
        mag = np.hypot(sx_leg, sy_leg)
        if mag > max_stroke:
            scale = max_stroke / mag
            sx_leg *= scale
            sy_leg *= scale

        # Phase for this leg's tripod
        leg_phase = phase if leg in TRIPOD_A else (phase + 0.5) % 1.0
        is_moving = mag > 1e-4

        if leg_phase < 0.5:  # SWING (foot in air moves from -stroke/2 to +stroke/2)
            s = leg_phase / 0.5
            fx = neutral[0] + (-0.5 + s) * sx_leg
            fy = neutral[1] + (-0.5 + s) * sy_leg
            fz = neutral[2] + (lift * np.sin(np.pi * s) if is_moving else 0.0)
        else:  # STANCE (foot on ground pushes from +stroke/2 to -stroke/2)
            s = (leg_phase - 0.5) / 0.5
            fx = neutral[0] + (0.5 - s) * sx_leg
            fy = neutral[1] + (0.5 - s) * sy_leg
            fz = neutral[2]
            stance_feet_body.append(leg_to_body_xy(leg, (fx, fy, fz)))

        foot_targets_leg[leg] = np.array([fx, fy, fz], dtype=float)
        try:
            q_rep = inverse_kinematics(fx, fy, fz, knee_down=True)
        except ValueError:
            # Fallback to safe neutral pose if extreme levelling + stroke hits boundary
            q_rep = inverse_kinematics(NOMINAL_FOOT[0], NOMINAL_FOOT[1], NOMINAL_FOOT[2], knee_down=True)
        joint_targets_webots[leg] = report_to_webots_angles(q_rep)

    margin = stability_margin([0.0, 0.0], stance_feet_body)
    return foot_targets_leg, joint_targets_webots, margin
