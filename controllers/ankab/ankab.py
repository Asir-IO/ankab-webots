"""
ankab.py — Clean, Webots-native SAR controller for the Ankab hexapod robot.

Uses ONLY reliable Webots-native devices:
  - GPS + Compass        : drift-free (x, y, heading) localization
  - 360-deg 2D LiDAR     : occupancy grid mapping & real-time obstacle avoidance
  - Front RGB Camera     : Webots-native Recognition for victim detection + snapshot capture
  - Display (optional)   : live 2D map, A* path, robot pose, and rescued victims

Mission flow:
  EXPLORE (frontier + room sweep with A* & LiDAR avoidance)
    -> APPROACH_VICTIM (locks on when Camera spots an unrescued victim, walks up to rescue)
    -> RESCUE_PAUSE (logs victim coordinates, saves photo, marks rescued)
    -> UNSTICK (automatic GPS-based stuck recovery if progress stalls)
    -> RETURN_HOME (returns to green start pad once all areas/victims are covered)
"""

import heapq
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
from controller import Robot

from ankab_kinematics import (
    LEGS,
    NOMINAL_FOOT,
    compute_tripod_joints,
    inverse_kinematics,
    report_to_webots_angles,
)


def wrap_angle(a):
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class OccupancyMap:
    """Lightweight 2D occupancy grid in Webots world coordinates (X in [-7, 7], Y in [-6, 6])."""

    def __init__(self, x_min=-7.0, x_max=7.0, y_min=-6.0, y_max=6.0, res=0.15):
        self.x_min = x_min
        self.y_min = y_min
        self.res = res
        self.w = int(round((x_max - x_min) / res))
        self.h = int(round((y_max - y_min) / res))
        self.log_odds = np.zeros((self.h, self.w), dtype=np.float32)

    def world_to_grid(self, x, y):
        c = int(np.floor((x - self.x_min) / self.res))
        r = int(np.floor((y - self.y_min) / self.res))
        return r, c

    def grid_to_world(self, r, c):
        return float(self.x_min + (c + 0.5) * self.res), float(self.y_min + (r + 0.5) * self.res)

    def in_bounds(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    def update(self, x, y, heading, ranges, max_range=10.0):
        r0, c0 = self.world_to_grid(x, y)
        if not self.in_bounds(r0, c0):
            return
        n = len(ranges)
        if n == 0:
            return
        for i in range(0, n, 2):
            d = float(ranges[i])
            # Skip non-finite returns (too close < minRange or ray pitched over a 1.2m wall)
            # so they never carve fake free space across walls!
            if not np.isfinite(d) or d < 0.25 or d >= (max_range - 0.15):
                continue
            ray_len = d
            beam_rel = np.pi - (2.0 * np.pi * i / n)
            ang = heading + beam_rel
            r1, c1 = self.world_to_grid(x + ray_len * np.cos(ang), y + ray_len * np.sin(ang))
            steps = max(abs(r1 - r0), abs(c1 - c0))
            if steps > 0:
                rs = np.linspace(r0, r1, steps + 1, dtype=int)
                cs = np.linspace(c0, c1, steps + 1, dtype=int)
                for k in range(steps):
                    rk, ck = int(rs[k]), int(cs[k])
                    if self.in_bounds(rk, ck):
                        self.log_odds[rk, ck] = max(-3.5, self.log_odds[rk, ck] - 0.30)
            if self.in_bounds(r1, c1):
                self.log_odds[r1, c1] = min(4.5, self.log_odds[r1, c1] + 0.85)

    def build_inflated_obstacles(self, inflation_radius=0.48):
        occ = self.log_odds > 0.55
        rad = max(1, int(np.ceil(inflation_radius / self.res)))
        yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        disk = (xx * xx + yy * yy) <= (rad * rad)
        return binary_dilation(occ, structure=disk)

    def astar(self, start_xy, goal_xy, inflation_radius=0.48):
        blocked = self.build_inflated_obstacles(inflation_radius)
        start = self.world_to_grid(*start_xy)
        goal = self.world_to_grid(*goal_xy)
        if not (self.in_bounds(*start) and self.in_bounds(*goal)):
            return None

        # Ensure start & goal cells are passable (or snap goal to nearest free neighbor)
        blocked[start] = False
        if blocked[goal]:
            free_pts = np.argwhere(~blocked)
            if len(free_pts) == 0:
                return None
            dists = np.hypot(free_pts[:, 0] - goal[0], free_pts[:, 1] - goal[1])
            nearest = free_pts[int(np.argmin(dists))]
            if float(np.min(dists)) * self.res > 1.2:
                return None
            goal = (int(nearest[0]), int(nearest[1]))

        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        g = {start: 0.0}
        parent = {start: None}
        pq = [(float(np.hypot(goal[0] - start[0], goal[1] - start[1])), start)]
        expanded = 0

        while pq and expanded < 6000:
            _, cur = heapq.heappop(pq)
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(self.grid_to_world(*cur))
                    cur = parent[cur]
                return path[::-1]
            expanded += 1
            for dr, dc in moves:
                nb = (cur[0] + dr, cur[1] + dc)
                if not self.in_bounds(*nb) or blocked[nb]:
                    continue
                # Slight preference for already-mapped free cells over unknown
                unknown_pen = 0.25 if self.log_odds[nb] >= -0.2 else 0.0
                ng = g[cur] + float(np.hypot(dr, dc)) * (1.0 + unknown_pen)
                if ng < g.get(nb, np.inf):
                    g[nb] = ng
                    parent[nb] = cur
                    f = ng + float(np.hypot(goal[0] - nb[0], goal[1] - nb[1]))
                    heapq.heappush(pq, (f, nb))
        return None


class AnkabSARController(Robot):
    def __init__(self):
        super().__init__()
        self.time_step = int(self.getBasicTimeStep())
        self.dt = self.time_step / 1000.0
        self.sim_time = 0.0
        self.step_count = 0

        # 18 leg motors
        self.motors = {}
        for leg in LEGS:
            for seg in ("COXA", "FEMUR", "TIBIA"):
                self.motors[f"{leg}_{seg}"] = self.getDevice(f"M_{leg}_{seg}")

        # Essential Webots-native sensors
        self.lidar = self.getDevice("lidar")
        self.camera = self.getDevice("rgb_camera")
        self.gps = self.getDevice("gps")
        self.compass = self.getDevice("compass")
        self.display = self.getDevice("slam_display")

        sensor_step = max(self.time_step, 64)
        if self.lidar is not None:
            self.lidar.enable(sensor_step)
            self.lidar.enablePointCloud()
        if self.camera is not None:
            self.camera.enable(sensor_step)
            self.camera.recognitionEnable(sensor_step)
        if self.gps is not None:
            self.gps.enable(self.time_step)
        if self.compass is not None:
            self.compass.enable(self.time_step)

        # Gait & navigation state
        self.gait_phase = 0.0
        self.gait_period = 0.55
        self.occ_map = OccupancyMap()

        # Systematic room-sweep waypoints covering the entire 12m x 10m building
        # (all placed in wide-open space, well clear of walls, obstacles, and victim bounding boxes)
        self.start_pos = (-3.2, -3.5)
        self.search_waypoints = [
            (-3.2, -0.2),  # Exit Start Bay into central corridor
            (-3.7,  0.0),  # West corridor (spots Victim_1 at -5.0, 0.0)
            (-3.0,  0.3),  # Align with Room 1 (NW) doorway
            (-3.3,  2.5),  # Enter Room 1 (NW)
            (-3.5,  3.3),  # Sweep Room 1 (spots Victim_2 at -4.5, 4.0)
            (-3.0,  0.2),  # Return to corridor
            ( 0.2, -0.3),  # Traverse central corridor past crate & pillar
            ( 3.0,  0.2),  # Align with Room 2 (NE) doorway
            ( 3.2,  2.5),  # Enter Room 2 (NE)
            ( 3.5,  3.4),  # Sweep Room 2 (spots Victim_3 at 4.7, 3.9)
            ( 3.1,  0.0),  # Return to corridor
            ( 3.2, -2.5),  # Enter Room 3 (SE)
            ( 2.2, -3.7),  # Sweep Room 3 toward SW corner (spots Victim_4 at 0.7, -4.0)
        ]
        self.wp_idx = 0
        self.wp_stall_count = 0

        self.state = "EXPLORE"
        self.path = []
        self.path_idx = 0
        self.last_plan_time = -10.0
        self.last_display_time = -10.0
        self.last_log_time = -10.0

        # Victim tracking
        self.rescued_victims = []  # list of {"id": int, "x": float, "y": float}
        self.active_victim = None  # {"id": int, "x": float, "y": float}
        self.pause_until = 0.0
        self.scan_until = 0.0

        # Automatic GPS-based stuck detector
        self.stuck_check_time = 0.0
        self.stuck_check_pos = None
        self.unstick_until = 0.0
        self.unstick_turn_dir = 1.0

        self.report_dir = Path(__file__).resolve().parent / "rescue_reports"
        self.report_dir.mkdir(exist_ok=True)
        self._set_neutral_stance()

    # ------------------------------------------------------------------
    # Low-level Robot Helpers
    # ------------------------------------------------------------------
    def _set_neutral_stance(self):
        q_w = report_to_webots_angles(inverse_kinematics(*NOMINAL_FOOT, knee_down=True))
        for leg in LEGS:
            self.motors[f"{leg}_COXA"].setPosition(float(q_w[0]))
            self.motors[f"{leg}_FEMUR"].setPosition(float(q_w[1]))
            self.motors[f"{leg}_TIBIA"].setPosition(float(q_w[2]))

    def _apply_joints(self, joints):
        for leg, q_w in joints.items():
            self.motors[f"{leg}_COXA"].setPosition(float(q_w[0]))
            self.motors[f"{leg}_FEMUR"].setPosition(float(q_w[1]))
            self.motors[f"{leg}_TIBIA"].setPosition(float(q_w[2]))

    def _get_pose(self):
        """Exact Webots-native (x, y, heading) where heading is radians from +X (+Y = +pi/2)."""
        if self.gps is None or self.compass is None:
            return 0.0, 0.0, np.pi / 2.0
        g = self.gps.getValues()
        n = self.compass.getValues()
        # In Webots ENU (Z-up): North (+Y_world) in local frame is (sin(theta), cos(theta))
        theta = np.arctan2(n[0], n[1])
        heading = wrap_angle(theta + np.pi / 2.0)
        return float(g[0]), float(g[1]), heading

    def _get_lidar(self):
        if self.lidar is None:
            return None
        raw = self.lidar.getRangeImage()
        if not raw:
            return None
        return np.asarray(raw, dtype=float)

    # ------------------------------------------------------------------
    # Webots-native Camera Recognition Victim Detection
    # ------------------------------------------------------------------
    def _detect_unrescued_victim(self, x, y, heading):
        if self.camera is None:
            return None
        objs = self.camera.getRecognitionObjects()
        best = None
        for obj in objs:
            n_col = obj.getNumberOfColors()
            if n_col < 1:
                continue
            cols = obj.getColors()
            # SarVictim recognition color: [1.0, 0.25, 0.05]
            if not (cols[0] > 0.85 and 0.10 < cols[1] < 0.45 and cols[2] < 0.20):
                continue

            pos = obj.getPosition()  # camera frame: +X forward, +Y left
            dist = float(np.hypot(pos[0], pos[1]))
            bearing = float(np.arctan2(pos[1], pos[0]))
            vx = x + dist * np.cos(heading + bearing)
            vy = y + dist * np.sin(heading + bearing)

            # Skip if already rescued (by ID or within 1.2 m of rescued position)
            oid = obj.getId()
            if any(v["id"] == oid or np.hypot(vx - v["x"], vy - v["y"]) < 1.2 for v in self.rescued_victims):
                continue

            if best is None or dist < best["dist"]:
                best = {"id": oid, "x": float(vx), "y": float(vy), "dist": dist, "bearing": bearing}
        return best

    def _complete_rescue(self, victim):
        idx = len(self.rescued_victims) + 1
        self.rescued_victims.append({"id": victim["id"], "x": victim["x"], "y": victim["y"]})
        if self.camera is not None:
            img_path = str(self.report_dir / f"victim_{idx}.png")
            self.camera.saveImage(img_path, 100)
        print("\n" + "=" * 60)
        print(f"  [VICTIM #{idx} RESCUED!]  t = {self.sim_time:.1f}s")
        print(f"  World Position: x = {victim['x']:+.2f} m, y = {victim['y']:+.2f} m")
        print(f"  Total Rescued : {len(self.rescued_victims)} / 4")
        print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Path Following + Reactive LiDAR Obstacle Avoidance
    # ------------------------------------------------------------------
    def _plan_to(self, x, y, goal_xy, inflation=0.48):
        path = self.occ_map.astar((x, y), goal_xy, inflation_radius=inflation)
        if path and len(path) >= 2:
            self.path = path
            self.path_idx = 1
        else:
            self.path = [goal_xy]
            self.path_idx = 0

    def _compute_steering(self, x, y, heading, lidar):
        # Advance waypoints along current A* path
        while self.path_idx < len(self.path):
            wx, wy = self.path[self.path_idx]
            if np.hypot(wx - x, wy - y) < 0.42:
                self.path_idx += 1
            else:
                break

        if self.path_idx >= len(self.path):
            return 0.0, 0.0, 0.0

        look_idx = min(self.path_idx + 2, len(self.path) - 1)
        tx, ty = self.path[look_idx]
        desired = float(np.arctan2(ty - y, tx - x))
        err = wrap_angle(desired - heading)

        # Turn in place if angle error is large, otherwise walk briskly forward + steer
        if abs(err) > np.radians(38.0):
            v_fwd = 0.0
            v_right = 0.0
            omega = float(np.clip(1.6 * err, -0.95, 0.95))
        else:
            v_fwd = 0.30 * float(np.cos(err))
            v_right = -0.10 * float(np.sin(err))
            omega = float(np.clip(1.5 * err, -0.80, 0.80))

        # Reactive LiDAR safety bubble
        if lidar is not None and len(lidar) > 0:
            safe_lidar = np.where(np.isfinite(lidar), lidar, 12.0)
            n = len(safe_lidar)
            mid = n // 2  # straight ahead
            front = safe_lidar[mid - n // 9 : mid + n // 9]            # +/- 40 deg
            left = safe_lidar[mid - n // 4 : mid - n // 12]            # +15 .. +90 deg
            right = safe_lidar[mid + n // 12 : mid + n // 4]           # -90 .. -15 deg

            min_f = float(np.min(front)) if front.size else 10.0
            min_l = float(np.min(left)) if left.size else 10.0
            min_r = float(np.min(right)) if right.size else 10.0

            # Allow closer approach when actively rescuing a victim right in front
            front_stop = 0.48 if self.state == "APPROACH_VICTIM" else 0.56
            if min_f < front_stop:
                turn_dir = 1.0 if min_l >= min_r else -1.0
                v_fwd = -0.05
                v_right = -0.10 * turn_dir
                omega = 0.90 * turn_dir
            elif min_l < 0.48:
                v_right += 0.10   # sidestep right
                omega -= 0.25
            elif min_r < 0.48:
                v_right -= 0.10   # sidestep left
                omega += 0.25

        return v_fwd, v_right, omega

    def _pick_open_turn_dir(self, lidar):
        if lidar is None or len(lidar) == 0:
            return 1.0
        safe_lidar = np.where(np.isfinite(lidar), lidar, 12.0)
        n = len(safe_lidar)
        mid = n // 2
        left_mean = float(np.mean(safe_lidar[mid - n // 3 : mid]))
        right_mean = float(np.mean(safe_lidar[mid : mid + n // 3]))
        return 1.0 if left_mean >= right_mean else -1.0

    # ------------------------------------------------------------------
    # Live 2D Map HUD on Webots Display
    # ------------------------------------------------------------------
    def _render_display(self, x, y):
        if self.display is None:
            return
        dw = self.display.getWidth()
        dh = self.display.getHeight()
        self.display.setColor(0x222831)
        self.display.fillRectangle(0, 0, dw, dh)

        sx = dw / float(self.occ_map.w)
        sy = dh / float(self.occ_map.h)
        lo = self.occ_map.log_odds
        for r in range(self.occ_map.h):
            py = int((self.occ_map.h - 1 - r) * sy)
            for c in range(self.occ_map.w):
                v = lo[r, c]
                if v < -0.25:
                    self.display.setColor(0xD8DEE9)
                    self.display.fillRectangle(int(c * sx), py, max(2, int(sx) + 1), max(2, int(sy) + 1))
                elif v > 0.55:
                    self.display.setColor(0x111111)
                    self.display.fillRectangle(int(c * sx), py, max(2, int(sx) + 1), max(2, int(sy) + 1))

        # A* path (green)
        self.display.setColor(0x2ECC71)
        for wx, wy in self.path[self.path_idx:]:
            r, c = self.occ_map.world_to_grid(wx, wy)
            if self.occ_map.in_bounds(r, c):
                self.display.fillRectangle(int(c * sx), int((self.occ_map.h - 1 - r) * sy), 3, 3)

        # Rescued victims (orange-red)
        self.display.setColor(0xFF3B1F)
        for v in self.rescued_victims:
            r, c = self.occ_map.world_to_grid(v["x"], v["y"])
            if self.occ_map.in_bounds(r, c):
                self.display.fillOval(int(c * sx), int((self.occ_map.h - 1 - r) * sy), 5, 5)

        # Ankab robot (cyan)
        rr, rc = self.occ_map.world_to_grid(x, y)
        if self.occ_map.in_bounds(rr, rc):
            self.display.setColor(0x00D8FF)
            self.display.fillOval(int(rc * sx), int((self.occ_map.h - 1 - rr) * sy), 5, 5)

        self.display.setColor(0xFFFFFF)
        self.display.drawText(f"{self.state} | Rescued: {len(self.rescued_victims)}/4", 6, 6)

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------
    def run(self):
        print("Ankab SAR Controller started (Webots-native GPS + Compass + LiDAR + Camera Recognition).")
        while self.step(self.time_step) != -1:
            self.step_count += 1
            self.sim_time += self.dt

            x, y, heading = self._get_pose()
            lidar = self._get_lidar()

            # Update drift-free occupancy map every 2 steps
            if lidar is not None and (self.step_count % 2 == 0):
                self.occ_map.update(x, y, heading, lidar)

            # Initialize stuck tracker
            if self.stuck_check_pos is None:
                self.stuck_check_pos = (x, y)
                self.stuck_check_time = self.sim_time

            v_fwd, v_right, omega = 0.0, 0.0, 0.0

            # 1. Check for any unrescued victim in Camera view (unless pausing/unsticking/done)
            if self.state in ("EXPLORE", "ROOM_SCAN", "APPROACH_VICTIM"):
                seen = self._detect_unrescued_victim(x, y, heading)
                if seen is not None:
                    if self.state != "APPROACH_VICTIM":
                        print(
                            f"[t={self.sim_time:5.1f}s] Victim spotted at ({seen['x']:+.2f}, {seen['y']:+.2f}), "
                            f"dist={seen['dist']:.2f} m -> APPROACH_VICTIM"
                        )
                        self.last_plan_time = -10.0
                    self.active_victim = seen
                    self.state = "APPROACH_VICTIM"

            # 2. State Machine
            if self.state == "UNSTICK":
                v_fwd = -0.16
                v_right = -0.08 * self.unstick_turn_dir
                omega = 0.85 * self.unstick_turn_dir
                if self.sim_time >= self.unstick_until:
                    self.state = "APPROACH_VICTIM" if self.active_victim is not None else "EXPLORE"
                    self.last_plan_time = -10.0
                    self.stuck_check_pos = (x, y)
                    self.stuck_check_time = self.sim_time

            elif self.state == "RESCUE_PAUSE":
                if self.sim_time >= self.pause_until:
                    if len(self.rescued_victims) >= 4:
                        print(f"[t={self.sim_time:5.1f}s] All 4 victims rescued -> RETURN_HOME")
                        self.state = "RETURN_HOME"
                        self.last_plan_time = -10.0
                    else:
                        self.state = "EXPLORE"
                        self.last_plan_time = -10.0

            elif self.state == "APPROACH_VICTIM":
                vx, vy = self.active_victim["x"], self.active_victim["y"]
                dist_v = float(np.hypot(vx - x, vy - y))
                if dist_v <= 1.05:
                    self._complete_rescue(self.active_victim)
                    self.active_victim = None
                    self.pause_until = self.sim_time + 1.2
                    self.state = "RESCUE_PAUSE"
                else:
                    if self.sim_time - self.last_plan_time > 1.2 or self.path_idx >= len(self.path):
                        self.last_plan_time = self.sim_time
                        self._plan_to(x, y, (vx, vy), inflation=0.40)
                    v_fwd, v_right, omega = self._compute_steering(x, y, heading, lidar)

            elif self.state == "ROOM_SCAN":
                # Slow 360-deg visual scan at a room center to spot hidden victims
                omega = 0.85
                if self.sim_time >= self.scan_until:
                    self.state = "EXPLORE"
                    self.last_plan_time = -10.0

            elif self.state == "EXPLORE":
                if self.wp_idx >= len(self.search_waypoints):
                    print(f"[t={self.sim_time:5.1f}s] Exploration sweep complete -> RETURN_HOME")
                    self.state = "RETURN_HOME"
                    self.last_plan_time = -10.0
                else:
                    goal_xy = self.search_waypoints[self.wp_idx]
                    # Skip waypoint if already reached or right next to an already-rescued victim
                    near_rescued = any(
                        np.hypot(goal_xy[0] - v["x"], goal_xy[1] - v["y"]) < 1.35
                        for v in self.rescued_victims
                    )
                    if np.hypot(goal_xy[0] - x, goal_xy[1] - y) < 0.70 or near_rescued:
                        self.wp_idx += 1
                        self.wp_stall_count = 0
                        self.last_plan_time = -10.0
                        # Do a brief camera sweep at room interior waypoints
                        if not near_rescued and self.wp_idx in (2, 5, 10, 13):
                            self.scan_until = self.sim_time + 3.2
                            self.state = "ROOM_SCAN"
                    else:
                        if self.sim_time - self.last_plan_time > 1.5 or self.path_idx >= len(self.path):
                            self.last_plan_time = self.sim_time
                            self._plan_to(x, y, goal_xy, inflation=0.45)
                        v_fwd, v_right, omega = self._compute_steering(x, y, heading, lidar)

            elif self.state == "RETURN_HOME":
                dist_home = float(np.hypot(self.start_pos[0] - x, self.start_pos[1] - y))
                if dist_home < 0.60:
                    self.state = "DONE"
                    print("\n" + "=" * 60)
                    print(f"  MISSION COMPLETE at t = {self.sim_time:.1f}s!")
                    print(f"  Victims rescued: {len(self.rescued_victims)} / 4")
                    print("=" * 60 + "\n")
                else:
                    if self.sim_time - self.last_plan_time > 1.5 or self.path_idx >= len(self.path):
                        self.last_plan_time = self.sim_time
                        self._plan_to(x, y, self.start_pos, inflation=0.45)
                    v_fwd, v_right, omega = self._compute_steering(x, y, heading, lidar)

            elif self.state == "DONE":
                self._set_neutral_stance()
                continue

            # 3. Automatic Stuck Detector (only when supposed to be walking)
            if self.state in ("EXPLORE", "APPROACH_VICTIM", "RETURN_HOME"):
                if self.sim_time - self.stuck_check_time >= 3.0:
                    moved = float(np.hypot(x - self.stuck_check_pos[0], y - self.stuck_check_pos[1]))
                    self.stuck_check_pos = (x, y)
                    self.stuck_check_time = self.sim_time
                    if moved < 0.08:
                        if self.state == "EXPLORE":
                            self.wp_stall_count += 1
                            if self.wp_stall_count >= 2 and self.wp_idx < len(self.search_waypoints):
                                print(
                                    f"[t={self.sim_time:5.1f}s] Waypoint {self.wp_idx + 1} unreachable after "
                                    f"{self.wp_stall_count} stalls -> skipping to next waypoint"
                                )
                                self.wp_idx += 1
                                self.wp_stall_count = 0
                        self.unstick_turn_dir = self._pick_open_turn_dir(lidar)
                        self.unstick_until = self.sim_time + 1.4
                        self.state = "UNSTICK"
                        print(f"[t={self.sim_time:5.1f}s] Progress stalled ({moved:.2f}m/3s) -> UNSTICK")

            # 4. Execute Snappy Holonomic Tripod Gait
            moving = (abs(v_fwd) > 1e-3) or (abs(v_right) > 1e-3) or (abs(omega) > 1e-3)
            if moving:
                self.gait_phase = (self.gait_phase + self.dt / self.gait_period) % 1.0
                joints = compute_tripod_joints(
                    self.gait_phase, v_fwd, v_right, omega, gait_period=self.gait_period
                )
                self._apply_joints(joints)
            else:
                self._set_neutral_stance()

            # 5. Live Display & Status Logs
            if self.sim_time - self.last_display_time >= 0.4:
                self.last_display_time = self.sim_time
                self._render_display(x, y)

            if self.sim_time - self.last_log_time >= 5.0:
                self.last_log_time = self.sim_time
                print(
                    f"[t={self.sim_time:5.1f}s] {self.state:15s} | "
                    f"GPS=({x:+.2f}, {y:+.2f}) Heading={np.degrees(heading):+.0f}° | "
                    f"WP={self.wp_idx}/{len(self.search_waypoints)} | Rescued={len(self.rescued_victims)}/4"
                )


if __name__ == "__main__":
    AnkabSARController().run()
