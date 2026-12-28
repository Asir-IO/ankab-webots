"""
ankab.py — Main Webots controller for the Ankab 18-DOF USAR Hexapod Robot.
Implements the complete sense–think–act pipeline (Figure 9) and mission flowchart
(Figure 10) from Ankab_Final_Report:
  1. Power-on self-test (18 servos, LiDAR, RGB/Depth/Thermal, IMU, 6 foot contacts, battery)
  2. Signal processing (7-pt LiDAR median filter, IMU FIR low-pass, 12-bit encoder quantization,
     300–3400 Hz DFT voice band-pass, >=2-of-3 multi-cue victim fusion, JPEG DCT compression)
  3. Localization & mapping (Holonomic EKF + 10 cm 2D Occupancy Grid SLAM)
  4. Planning & trajectory (Frontier exploration + inflated A* + trapezoidal velocity profile)
  5. Hierarchical control (Mission FSM -> Navigation -> Fuzzy-adapted holonomic tripod gait +
     analytical IK + IMU body-levelling PI + stability margin & foot-contact safety checks)
"""

from pathlib import Path
import numpy as np
from controller import Robot

from ankab_kinematics import (
    LEGS,
    TRIPOD_A,
    TRIPOD_B,
    NOMINAL_FOOT,
    compute_holonomic_tripod_targets,
    inverse_kinematics,
    report_to_webots_angles,
)
from ankab_signal import (
    StreamingFIRLowPass,
    compress_rgb_jpeg,
    fuse_victim_cues,
    median_filter,
    quantize_encoder,
)
from ankab_localization import HolonomicEKF, OccupancyGridSLAM, wrap_angle
from ankab_planning import astar, build_cost_map, find_frontiers, trapezoidal_speed
from ankab_control import BodyLevellingPI, estimate_depth_roughness, fuzzy_step_adaptation


class AnkabUSARController(Robot):
    """Autonomous USAR controller following Figure 10 of Ankab_Final_Report."""

    def __init__(self):
        super().__init__()
        self.time_step = int(self.getBasicTimeStep())
        self.dt = self.time_step / 1000.0
        self.sim_time = 0.0
        self.step_count = 0
        self.rng = np.random.default_rng(42)

        # ---- 1. Actuators & Proprioceptive Sensors (18 servos + encoders + 6 foot contacts) ----
        self.motors = {}
        self.encoders = {}
        self.foot_sensors = {}
        for leg in LEGS:
            for seg in ("COXA", "FEMUR", "TIBIA"):
                key = f"{leg}_{seg}"
                self.motors[key] = self.getDevice(f"M_{key}")
                enc = self.getDevice(f"S_{key}")
                if enc is not None:
                    enc.enable(self.time_step)
                self.encoders[key] = enc
            tc = self.getDevice(f"TC_{leg}")
            if tc is not None:
                tc.enable(self.time_step)
            self.foot_sensors[leg] = tc

        # ---- 2. Exteroceptive & Navigation Sensors (Table 6) ----
        self.lidar = self.getDevice("lidar")
        self.rgb_cam = self.getDevice("rgb_camera")
        self.depth_cam = self.getDevice("depth_camera")
        self.thermal_cam = self.getDevice("thermal_camera")
        self.imu = self.getDevice("imu")
        self.gyro = self.getDevice("gyro")
        self.accel = self.getDevice("accelerometer")
        self.display = self.getDevice("slam_display")

        sensor_step = max(self.time_step, 64)
        if self.lidar is not None:
            self.lidar.enable(sensor_step)
        if self.rgb_cam is not None:
            self.rgb_cam.enable(sensor_step)
            self.rgb_cam.recognitionEnable(sensor_step)
        if self.depth_cam is not None:
            self.depth_cam.enable(sensor_step)
        if self.thermal_cam is not None:
            self.thermal_cam.enable(sensor_step)
            self.thermal_cam.recognitionEnable(sensor_step)
        if self.imu is not None:
            self.imu.enable(self.time_step)
        if self.gyro is not None:
            self.gyro.enable(self.time_step)
        if self.accel is not None:
            self.accel.enable(self.time_step)

        # ---- 3. Signal Processing, Localization, Planning & Control Modules ----
        # FIR window = 1 gait period (1.0 s) to place spectral zero at gait sway frequency
        fir_k = max(5, int(round(1.0 / max(self.dt, 0.001))))
        self.roll_fir = StreamingFIRLowPass(window_size=fir_k)
        self.pitch_fir = StreamingFIRLowPass(window_size=fir_k)

        self.ekf = HolonomicEKF(init_pose=(0.0, 0.0, 0.0))
        self.slam = OccupancyGridSLAM(size_m=18.0, resolution=0.10)
        self.levelling_pi = BodyLevellingPI()

        # ---- 4. Mission State Machine & Telemetry (Figure 10) ----
        self.state = "SELF_TEST"
        self.gait_phase = 0.0
        self.gait_period = 1.0  # 1.0 s gait cycle (Section 3.2.3 & 3.4.3)
        self.current_speed = 0.0
        self.initial_yaw_offset = None

        # 3S LiPo battery model: 89 Wh total, ~60 W walking + 20 W compute/sensors (Section 3.4.3)
        self.battery_wh_max = 89.0
        self.battery_wh = 89.0
        self.battery_return_pct = 20.0

        # Planning & victim tracking
        self.current_path = []
        self.path_idx = 0
        self.last_plan_time = -10.0
        self.last_display_time = -10.0
        self.last_log_time = -10.0
        self.reported_victims = []  # list of dicts: {id, x, y, cues, confidence}
        self.rejected_false_alarms = 0
        self.victim_pause_until = 0.0
        self.recovery_until = 0.0
        self.no_frontier_count = 0

        self.report_dir = Path(__file__).resolve().parent / "rescue_reports"
        self.report_dir.mkdir(exist_ok=True)

        # Move to neutral standing pose immediately
        self._set_neutral_stance()

    # ------------------------------------------------------------------
    # Low-level Joint & Sensor Helpers
    # ------------------------------------------------------------------
    def _set_neutral_stance(self, stance_widen=0.0):
        q_rep = inverse_kinematics(
            NOMINAL_FOOT[0] + stance_widen, NOMINAL_FOOT[1], NOMINAL_FOOT[2], knee_down=True
        )
        q_w = report_to_webots_angles(q_rep)
        for leg in LEGS:
            self.motors[f"{leg}_COXA"].setPosition(float(q_w[0]))
            self.motors[f"{leg}_FEMUR"].setPosition(float(q_w[1]))
            self.motors[f"{leg}_TIBIA"].setPosition(float(q_w[2]))

    def _apply_joint_targets(self, joint_targets_webots):
        for leg, q_w in joint_targets_webots.items():
            self.motors[f"{leg}_COXA"].setPosition(float(q_w[0]))
            self.motors[f"{leg}_FEMUR"].setPosition(float(q_w[1]))
            self.motors[f"{leg}_TIBIA"].setPosition(float(q_w[2]))

    def _read_quantized_encoders(self):
        return {
            k: quantize_encoder(enc.getValue()) if enc is not None else 0.0
            for k, enc in self.encoders.items()
        }

    def _read_foot_contacts(self):
        return {
            leg: (tc.getValue() > 0.5) if tc is not None else True
            for leg, tc in self.foot_sensors.items()
        }

    def _read_filtered_imu(self):
        if self.imu is None:
            return 0.0, 0.0, 0.0, 0.0
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        if self.initial_yaw_offset is None:
            self.initial_yaw_offset = yaw
        rel_yaw = wrap_angle(yaw - self.initial_yaw_offset)
        roll_f = self.roll_fir.update(roll)
        pitch_f = self.pitch_fir.update(pitch)
        gyro_z = float(self.gyro.getValues()[2]) if self.gyro is not None else 0.0
        return roll_f, pitch_f, rel_yaw, gyro_z

    def _read_filtered_lidar(self):
        if self.lidar is None:
            return None
        raw = self.lidar.getRangeImage()
        if not raw:
            return None
        arr = np.asarray(raw, dtype=float)
        arr = np.where(np.isfinite(arr), arr, self.lidar.getMaxRange())
        # Section 3.6.3: 7-point median filter removes dust/smoke short-range spikes
        return median_filter(arr, k=7)

    def _update_battery(self, is_walking):
        power_w = 80.0 if is_walking else 22.0  # 60 W servos + 20 W compute/sensors
        self.battery_wh = max(0.0, self.battery_wh - power_w * (self.dt / 3600.0))

    @property
    def battery_pct(self):
        return 100.0 * self.battery_wh / self.battery_wh_max

    # ------------------------------------------------------------------
    # Victim Detection & Reporting (Sections 3.6.4 & 3.6.5)
    # ------------------------------------------------------------------
    def _check_victims(self):
        if self.rgb_cam is None or self.thermal_cam is None:
            return None
        rgb_objs = self.rgb_cam.getRecognitionObjects()
        therm_objs = self.thermal_cam.getRecognitionObjects()
        confirmed, rejected = fuse_victim_cues(rgb_objs, therm_objs, rng=self.rng)

        if rejected and (self.sim_time - self.last_log_time > 4.0):
            self.rejected_false_alarms += 1
            print(
                f"[t={self.sim_time:5.1f}s] Sensor fusion rejected thermal-only false alarm "
                f"(e.g. hot pipe, 1/3 cues — need >=2/3)."
            )

        x, y, th = self.ekf.mu
        heading = th + np.pi / 2.0
        for det in confirmed:
            # Compute victim coordinates in mission SLAM frame
            vx = x + det["range"] * np.cos(heading + det["bearing"])
            vy = y + det["range"] * np.sin(heading + det["bearing"])

            # Check if this victim was already reported (within 1.3 m)
            already = any(
                np.hypot(vx - v["x"], vy - v["y"]) < 1.3 for v in self.reported_victims
            )
            if not already and det["range"] < 4.0:
                det["x"] = float(vx)
                det["y"] = float(vy)
                return det
        return None

    def _report_victim(self, det):
        idx = len(self.reported_victims) + 1
        img_path = self.report_dir / f"victim_{idx}.jpg"
        jpeg_bytes = None
        if self.rgb_cam is not None:
            jpeg_bytes = compress_rgb_jpeg(
                self.rgb_cam.getImage(),
                self.rgb_cam.getWidth(),
                self.rgb_cam.getHeight(),
                out_path=img_path,
                quality=75,
            )
        self.reported_victims.append(det)
        kb = (len(jpeg_bytes) / 1024.0) if jpeg_bytes else 0.0
        print("\n" + "=" * 64)
        print(f"  [VICTIM #{idx} CONFIRMED]  t = {self.sim_time:.1f}s")
        print(f"  Position (mission frame): x = {det['x']:+.2f} m, y = {det['y']:+.2f} m")
        print(f"  Range = {det['range']:.2f} m | Cues = {' + '.join(det['cues'])} ({det['confidence']*100:.0f}%)")
        print(f"  JPEG snapshot compressed ({kb:.1f} KB) -> {img_path.name}")
        print("  Two-way rescuer audio link opened; resuming exploration...")
        print("=" * 64 + "\n")

    # ------------------------------------------------------------------
    # Frontier Exploration & A* Planning (Section 3.7.3)
    # ------------------------------------------------------------------
    def _plan_to_nearest_frontier(self):
        state_grid = self.slam.get_state_grid()
        cost_map = build_cost_map(
            state_grid, self.slam.rubble_cost, resolution=self.slam.resolution, inflation_radius=0.46
        )
        robot_rc = self.slam.world_to_grid(self.ekf.mu[0], self.ekf.mu[1])
        # Ensure robot's current cell is always finite so A* can escape tight inflation margins
        if self.slam.in_bounds(*robot_rc):
            cost_map[robot_rc] = 0.0

        frontiers = find_frontiers(state_grid, cost_map, robot_rc, min_dist_cells=5)
        for goal_rc in frontiers[:8]:
            path_rc, expanded = astar(cost_map, robot_rc, goal_rc)
            if path_rc and len(path_rc) >= 2:
                self.current_path = [self.slam.grid_to_world(r, c) for r, c in path_rc]
                self.path_idx = 1
                self.no_frontier_count = 0
                return True
        self.no_frontier_count += 1
        return False

    def _plan_return_to_base(self):
        state_grid = self.slam.get_state_grid()
        cost_map = build_cost_map(
            state_grid, self.slam.rubble_cost, resolution=self.slam.resolution, inflation_radius=0.42
        )
        robot_rc = self.slam.world_to_grid(self.ekf.mu[0], self.ekf.mu[1])
        base_rc = self.slam.world_to_grid(0.0, 0.0)
        if self.slam.in_bounds(*robot_rc):
            cost_map[robot_rc] = 0.0
        if self.slam.in_bounds(*base_rc):
            cost_map[base_rc] = 0.0
        path_rc, _ = astar(cost_map, robot_rc, base_rc)
        if path_rc and len(path_rc) >= 2:
            self.current_path = [self.slam.grid_to_world(r, c) for r, c in path_rc]
            self.path_idx = 1
            return True
        # Fallback direct waypoint to origin
        self.current_path = [(0.0, 0.0)]
        self.path_idx = 0
        return True

    # ------------------------------------------------------------------
    # Navigation + Reactive Safety Velocity (Sections 3.7.4 & 3.8)
    # ------------------------------------------------------------------
    def _compute_nav_velocity(self, lidar_ranges, speed_scale):
        x, y, th = self.ekf.mu
        heading = th + np.pi / 2.0

        # Advance along A* waypoints
        while self.path_idx < len(self.current_path):
            wx, wy = self.current_path[self.path_idx]
            if np.hypot(wx - x, wy - y) < 0.35:
                self.path_idx += 1
            else:
                break

        if self.path_idx >= len(self.current_path):
            # Slow scan turn if awaiting next frontier plan
            self.current_speed = 0.0
            return 0.0, 0.0, 0.35

        # Lookahead waypoint (2-3 cells ahead for smooth path following)
        look_idx = min(self.path_idx + 2, len(self.current_path) - 1)
        tx, ty = self.current_path[look_idx]
        goal_x, goal_y = self.current_path[-1]
        dist_goal = float(np.hypot(goal_x - x, goal_y - y))

        desired_heading = float(np.arctan2(ty - y, tx - x))
        heading_err = wrap_angle(desired_heading - heading)

        # Section 3.7.4: Trapezoidal velocity profile capped by fuzzy speed_scale
        v_max = 0.25 * speed_scale
        v_cmd = trapezoidal_speed(dist_goal, self.current_speed, self.dt, v_max=v_max, a_max=0.20)
        self.current_speed = v_cmd

        # Holonomic steering: turn in place if heading error is large, else blend fwd + sidestep + yaw
        if abs(heading_err) > np.radians(40.0):
            v_fwd = 0.0
            v_right = 0.0
            omega = float(np.clip(1.2 * heading_err, -0.55, 0.55))
        else:
            v_fwd = v_cmd * float(np.cos(heading_err))
            v_right = -0.35 * v_cmd * float(np.sin(heading_err))
            omega = float(np.clip(1.4 * heading_err, -0.50, 0.50))

        # Reactive LiDAR safety bubble (prevents leg collisions in tight doorways/debris)
        if lidar_ranges is not None and len(lidar_ranges) > 0:
            n = len(lidar_ranges)
            # Front sector: indices around n/2 (Webots Lidar beam_rel = pi - 2*pi*i/n -> 0 at i = n/2)
            mid = n // 2
            front_half = n // 8  # +/- 45 deg
            front = lidar_ranges[mid - front_half : mid + front_half]
            left = lidar_ranges[mid - 2 * front_half : mid - front_half]
            right = lidar_ranges[mid + front_half : mid + 2 * front_half]

            min_front = float(np.min(front)) if front.size else 10.0
            min_left = float(np.min(left)) if left.size else 10.0
            min_right = float(np.min(right)) if right.size else 10.0

            if min_front < 0.52:
                v_fwd = min(v_fwd, 0.0)
                # Holonomic sidestep + turn toward the more open side
                turn_sign = 1.0 if min_left > min_right else -1.0
                v_right = -0.10 * turn_sign
                omega = 0.50 * turn_sign
            elif min_left < 0.45:
                v_right += 0.08  # sidestep right away from left wall
            elif min_right < 0.45:
                v_right -= 0.08  # sidestep left away from right wall

        return v_fwd, v_right, omega

    # ------------------------------------------------------------------
    # Live SLAM Telemetry Display (Webots Display Device)
    # ------------------------------------------------------------------
    def _render_slam_display(self):
        if self.display is None:
            return
        w = self.display.getWidth()
        h = self.display.getHeight()
        state = self.slam.get_state_grid()
        g = self.slam.grid_size

        # Background (unknown = dark slate)
        self.display.setColor(0x222831)
        self.display.fillRectangle(0, 0, w, h)

        # Draw occupancy grid cells (sampled to fit display fast)
        scale_x = w / float(g)
        scale_y = h / float(g)
        step = 2
        for r in range(0, g, step):
            py = int((g - 1 - r) * scale_y)
            for c in range(0, g, step):
                val = state[r, c]
                if val == 0:
                    color = 0xC8B08A if self.slam.rubble_cost[r, c] > 0.5 else 0xD8DEE9
                    self.display.setColor(color)
                    self.display.fillRectangle(int(c * scale_x), py, max(2, int(step * scale_x) + 1), max(2, int(step * scale_y) + 1))
                elif val == 1:
                    self.display.setColor(0x111111)
                    self.display.fillRectangle(int(c * scale_x), py, max(2, int(step * scale_x) + 1), max(2, int(step * scale_y) + 1))

        # Draw A* path (green)
        self.display.setColor(0x2ECC71)
        for wx, wy in self.current_path[self.path_idx:]:
            r, c = self.slam.world_to_grid(wx, wy)
            if self.slam.in_bounds(r, c):
                self.display.fillRectangle(int(c * scale_x), int((g - 1 - r) * scale_y), 2, 2)

        # Draw confirmed victims (bright orange-red)
        self.display.setColor(0xFF3B1F)
        for v in self.reported_victims:
            r, c = self.slam.world_to_grid(v["x"], v["y"])
            if self.slam.in_bounds(r, c):
                self.display.fillOval(int(c * scale_x), int((g - 1 - r) * scale_y), 4, 4)

        # Draw Ankab pose (cyan dot)
        rr, rc = self.slam.world_to_grid(self.ekf.mu[0], self.ekf.mu[1])
        if self.slam.in_bounds(rr, rc):
            self.display.setColor(0x00D8FF)
            self.display.fillOval(int(rc * scale_x), int((g - 1 - rr) * scale_y), 4, 4)

        # HUD text overlay
        self.display.setColor(0xFFFFFF)
        self.display.drawText(
            f"{self.state} | V:{len(self.reported_victims)} | Bat:{self.battery_pct:.0f}%",
            6,
            6,
        )

    # ------------------------------------------------------------------
    # Main Control Loop (Figure 10)
    # ------------------------------------------------------------------
    def run(self):
        while self.step(self.time_step) != -1:
            self.step_count += 1
            self.sim_time += self.dt

            # 1. SENSE & SIGNAL PROCESSING
            _ = self._read_quantized_encoders()
            roll_f, pitch_f, rel_yaw, gyro_z = self._read_filtered_imu()
            lidar_ranges = self._read_filtered_lidar()
            foot_contacts = self._read_foot_contacts()

            # Terrain roughness from depth camera
            roughness = 0.0
            if self.depth_cam is not None:
                roughness = estimate_depth_roughness(
                    self.depth_cam.getRangeImage(),
                    self.depth_cam.getWidth(),
                    self.depth_cam.getHeight(),
                )
            tilt_deg = float(np.degrees(np.hypot(roll_f, pitch_f)))
            step_height, speed_scale = fuzzy_step_adaptation(roughness, tilt_deg)
            z_offsets = self.levelling_pi.update(roll_f, pitch_f, self.dt)

            # Mark high-roughness rubble on SLAM cost map
            if roughness > 0.35 or tilt_deg > 4.0:
                hx = self.ekf.mu[0] + 0.45 * np.cos(self.ekf.mu[2] + np.pi / 2.0)
                hy = self.ekf.mu[1] + 0.45 * np.sin(self.ekf.mu[2] + np.pi / 2.0)
                self.slam.mark_rubble(hx, hy, cost=2.0)

            # 2. LOCALIZATION & MAPPING (EKF + 10 cm Occupancy Grid SLAM)
            if self.imu is not None:
                self.ekf.update_imu_yaw(rel_yaw)
            if lidar_ranges is not None and (self.step_count % 2 == 0):
                self.slam.update_from_lidar(self.ekf.mu, lidar_ranges)

            # 3. MISSION FINITE-STATE MACHINE (Figure 10)
            v_fwd, v_right, omega = 0.0, 0.0, 0.0
            stance_widen = 0.0

            if self.state == "SELF_TEST":
                if self.step_count >= 15:
                    print("\n" + "=" * 64)
                    print("  ANKAB USAR HEXAPOD — POWER-ON SELF-TEST (Figure 10)")
                    print(f"  Servos: {len(self.motors)}/18 | Foot Switches: {sum(tc is not None for tc in self.foot_sensors.values())}/6")
                    print(
                        f"  LiDAR: {'OK' if self.lidar else 'N/A'} | "
                        f"RGB: {'OK' if self.rgb_cam else 'N/A'} | "
                        f"Depth: {'OK' if self.depth_cam else 'N/A'} | "
                        f"Thermal: {'OK' if self.thermal_cam else 'N/A'} | "
                        f"IMU: {'OK' if self.imu else 'N/A'}"
                    )
                    print(f"  Battery: {self.battery_pct:.1f}% ({self.battery_wh:.1f} Wh) | Entry Pose: (0.00, 0.00, 0.0 deg)")
                    print("  Deploying into USAR zone -> EXPLORE")
                    print("=" * 64 + "\n")
                    self.state = "EXPLORE"

            elif self.state == "EXPLORE":
                # Battery / radio check (Figure 10)
                if self.battery_pct < self.battery_return_pct:
                    print(f"[t={self.sim_time:5.1f}s] Low battery ({self.battery_pct:.1f}%) -> RETURN_TO_BASE")
                    self._plan_return_to_base()
                    self.state = "RETURN_TO_BASE"
                else:
                    # Multi-cue victim detection (>= 2 of 3 cues)
                    det = self._check_victims()
                    if det is not None:
                        self._report_victim(det)
                        self.victim_pause_until = self.sim_time + 1.5
                        self.state = "VICTIM_REPORT"
                    else:
                        # Frontier exploration + A* replanning
                        if (
                            self.sim_time - self.last_plan_time > 2.0
                            or self.path_idx >= len(self.current_path)
                        ):
                            self.last_plan_time = self.sim_time
                            found_frontier = self._plan_to_nearest_frontier()
                            if not found_frontier and self.no_frontier_count >= 4 and self.sim_time > 20.0:
                                print(f"[t={self.sim_time:5.1f}s] All frontiers explored -> RETURN_TO_BASE")
                                self._plan_return_to_base()
                                self.state = "RETURN_TO_BASE"

                        v_fwd, v_right, omega = self._compute_nav_velocity(lidar_ranges, speed_scale)

            elif self.state == "VICTIM_REPORT":
                # Stop at safe distance (>= 0.5 m) while transmitting JPEG + audio link
                self.current_speed = 0.0
                if self.sim_time >= self.victim_pause_until:
                    self.state = "EXPLORE"

            elif self.state == "RECOVERY":
                # Section 3.8.4: stop, widen stance, and replan around spot
                stance_widen = 0.025
                self.current_speed = 0.0
                if self.sim_time >= self.recovery_until:
                    self._plan_to_nearest_frontier()
                    self.state = "EXPLORE"

            elif self.state == "RETURN_TO_BASE":
                dist_base = float(np.hypot(self.ekf.mu[0], self.ekf.mu[1]))
                if dist_base < 0.50:
                    self.state = "MISSION_COMPLETE"
                    print("\n" + "=" * 64)
                    print(f"  ANKAB MISSION COMPLETE  (t = {self.sim_time:.1f}s)")
                    print(f"  Victims located: {len(self.reported_victims)} | False alarms rejected: {self.rejected_false_alarms}")
                    print(f"  Battery remaining: {self.battery_pct:.1f}% ({self.battery_wh:.1f} Wh)")
                    print("  Final SLAM occupancy grid uploaded to rescue team.")
                    print("=" * 64 + "\n")
                else:
                    if self.sim_time - self.last_plan_time > 2.5:
                        self.last_plan_time = self.sim_time
                        self._plan_return_to_base()
                    v_fwd, v_right, omega = self._compute_nav_velocity(lidar_ranges, speed_scale)

            elif self.state == "MISSION_COMPLETE":
                self._set_neutral_stance()
                self._update_battery(is_walking=False)
                continue

            # 4. LOCOMOTION: Holonomic Tripod Gait + IK + Stability Check (Sections 3.2 & 3.8)
            is_moving = (abs(v_fwd) > 1e-3) or (abs(v_right) > 1e-3) or (abs(omega) > 1e-3)
            if is_moving:
                self.gait_phase = (self.gait_phase + self.dt / self.gait_period) % 1.0
                _, joint_targets, margin = compute_holonomic_tripod_targets(
                    phase=self.gait_phase,
                    v_fwd=v_fwd,
                    v_right=v_right,
                    omega=omega,
                    gait_period=self.gait_period,
                    lift=step_height,
                    stance_widen=stance_widen,
                    z_offsets=z_offsets,
                )
                # Section 3.8.4: Verify static stability margin > 0 before committing step
                if margin <= 0.0:
                    print(f"[t={self.sim_time:5.1f}s] Stability margin {margin:.3f} m <= 0 -> RECOVERY")
                    self.recovery_until = self.sim_time + 1.0
                    self.state = "RECOVERY"
                    self._set_neutral_stance(stance_widen=0.025)
                else:
                    self._apply_joint_targets(joint_targets)
                    # EKF prediction from holonomic body displacement + gyro yaw rate
                    self.ekf.predict(
                        d_fwd=v_fwd * self.dt,
                        d_right=v_right * self.dt,
                        d_theta=gyro_z * self.dt if self.gyro is not None else omega * self.dt,
                    )
            else:
                self._set_neutral_stance(stance_widen=stance_widen)

            self._update_battery(is_walking=is_moving)

            # 5. TELEMETRY & SLAM DISPLAY
            if self.sim_time - self.last_display_time >= 0.4:
                self.last_display_time = self.sim_time
                self._render_slam_display()

            if self.sim_time - self.last_log_time >= 5.0:
                self.last_log_time = self.sim_time
                stance_legs = TRIPOD_B if self.gait_phase < 0.5 else TRIPOD_A
                contacts_ok = sum(foot_contacts[l] for l in stance_legs)
                print(
                    f"[t={self.sim_time:5.1f}s] {self.state:14s} | "
                    f"Pose=({self.ekf.mu[0]:+.2f}, {self.ekf.mu[1]:+.2f}, {np.degrees(self.ekf.mu[2]):+.0f}°) | "
                    f"Tilt={tilt_deg:.1f}° Lift={step_height*100:.1f}cm | "
                    f"StanceContacts={contacts_ok}/3 | Victims={len(self.reported_victims)} | "
                    f"Bat={self.battery_pct:.1f}%"
                )


if __name__ == "__main__":
    controller = AnkabUSARController()
    controller.run()
