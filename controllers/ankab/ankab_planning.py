"""
ankab_planning.py — Frontier-based exploration, obstacle inflation, A* search, and trapezoidal velocity profile.
Implements Section 3.7.3 & 3.7.4 (Listing 7) of Ankab_Final_Report.
"""

import heapq
import numpy as np
from scipy.ndimage import binary_dilation


def build_cost_map(state_grid, rubble_cost, resolution=0.10, inflation_radius=0.45):
    """Section 3.7.3:
    Build traversability cost map from occupancy grid (-1 unknown, 0 free, 1 occupied):
      - Occupied cells inflated by robot radius -> np.inf (non-traversable)
      - Unknown cells -> slight traversal penalty (2.5) or blocked for pure free planning
      - Free cells -> 0.0 + rubble_cost (higher cost for rough rubble)
    """
    occ = (state_grid == 1)
    rad_cells = max(1, int(np.ceil(inflation_radius / resolution)))
    yy, xx = np.ogrid[-rad_cells : rad_cells + 1, -rad_cells : rad_cells + 1]
    disk = (xx * xx + yy * yy) <= (rad_cells * rad_cells)
    inflated_occ = binary_dilation(occ, structure=disk)

    cost = np.where(state_grid == 0, rubble_cost, 1.5).astype(np.float32)
    cost[inflated_occ] = np.inf
    return cost


def find_frontiers(state_grid, cost_map, robot_rc, min_dist_cells=5):
    """Section 3.7.3 (Yamauchi 1997):
    A frontier cell is a mapped FREE cell (0) adjacent to at least one UNKNOWN cell (-1)
    that is also traversable (finite cost in inflated cost_map).
    Clusters adjacent frontier cells and returns centroids sorted by distance to robot.
    """
    free = (state_grid == 0) & np.isfinite(cost_map)
    unknown = (state_grid == -1)

    # Check 4-neighbors for unknown
    adj_unknown = np.zeros_like(free)
    adj_unknown[1:, :] |= unknown[:-1, :]
    adj_unknown[:-1, :] |= unknown[1:, :]
    adj_unknown[:, 1:] |= unknown[:, :-1]
    adj_unknown[:, :-1] |= unknown[:, 1:]

    frontier_mask = free & adj_unknown
    pts = np.argwhere(frontier_mask)
    if len(pts) == 0:
        return []

    # Simple greedy spatial clustering (radius = 6 cells = 0.6 m)
    visited = np.zeros(len(pts), dtype=bool)
    clusters = []
    for i in range(len(pts)):
        if visited[i]:
            continue
        seed = pts[i]
        dists = np.hypot(pts[:, 0] - seed[0], pts[:, 1] - seed[1])
        members = np.where((~visited) & (dists <= 6.0))[0]
        visited[members] = True
        if len(members) >= 3:  # ignore tiny 1-2 cell noise specs
            # Pick the member closest to the cluster centroid so it's guaranteed traversable
            c_pts = pts[members]
            mean_rc = c_pts.mean(axis=0)
            best_idx = int(np.argmin(np.hypot(c_pts[:, 0] - mean_rc[0], c_pts[:, 1] - mean_rc[1])))
            rep = (int(c_pts[best_idx, 0]), int(c_pts[best_idx, 1]))
            d_robot = float(np.hypot(rep[0] - robot_rc[0], rep[1] - robot_rc[1]))
            if d_robot >= min_dist_cells:
                clusters.append((d_robot, rep, len(members)))

    clusters.sort(key=lambda item: item[0])
    return [c[1] for c in clusters]


def astar(cost, start, goal):
    """Listing 7 (Section 3.7.3): 8-connected A* search on the traversability cost map.
    g = distance * (1 + terrain cost); h = Euclidean distance.
    """
    h, w = cost.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w):
        return None, 0
    if not (0 <= goal[0] < h and 0 <= goal[1] < w):
        return None, 0
    if not np.isfinite(cost[goal]):
        return None, 0

    moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    g = {start: 0.0}
    parent = {start: None}
    open_set = [(float(np.hypot(goal[0] - start[0], goal[1] - start[1])), start)]
    expanded = 0
    max_expansions = 15000

    while open_set and expanded < max_expansions:
        _, node = heapq.heappop(open_set)
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1], expanded
        expanded += 1
        for dy, dx in moves:
            nb = (node[0] + dy, node[1] + dx)
            if not (0 <= nb[0] < h and 0 <= nb[1] < w):
                continue
            c_nb = cost[nb]
            # Allow escaping if the robot's own start cell is slightly inside inflation margin
            if not np.isfinite(c_nb):
                continue
            step = float(np.hypot(dy, dx)) * (1.0 + float(c_nb))
            new_g = g[node] + step
            if new_g < g.get(nb, np.inf):
                g[nb] = new_g
                parent[nb] = node
                f = new_g + float(np.hypot(goal[0] - nb[0], goal[1] - nb[1]))
                heapq.heappush(open_set, (f, nb))
    return None, expanded


def trapezoidal_speed(dist_remaining, current_speed, dt, v_max=0.25, a_max=0.20):
    """Section 3.7.4: Trapezoidal velocity profile (a = 0.2 m/s^2, v_max = 0.25 m/s).
    Smoothly accelerates, cruises, and decelerates to stop at the goal without shifting CoG.
    """
    if dist_remaining <= 0.05:
        return 0.0
    v_brake = float(np.sqrt(max(0.0, 2.0 * a_max * dist_remaining)))
    v_target = min(v_max, v_brake)
    max_dv = a_max * dt
    if v_target > current_speed + max_dv:
        return current_speed + max_dv
    if v_target < current_speed - max_dv:
        return max(0.0, current_speed - max_dv)
    return v_target
