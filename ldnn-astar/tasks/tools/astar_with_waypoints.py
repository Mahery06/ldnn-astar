import heapq
import math
import os
import numpy as np

from tools.metrics import Profile


NEIGHBORS = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH = os.path.join(_BASE_DIR, "result", "time.txt")
WALL_PATH = os.path.join(_BASE_DIR, "result", "wall_clock.txt")
ABLATION_PATH = os.path.join(_BASE_DIR, "result", "ablation.txt")

def _is_collision(chosen_point_x, chosen_point_y, former_point_x, former_point_y, env: dict) -> int:
    vertical_barriers = env.get("Vertical Barriers", [])
    horizontal_barriers = env.get("Horizontal Barriers", [])
    tensor_test = np.array([[chosen_point_x - former_point_x], [chosen_point_y - former_point_y]])

    for vertical_barrier in vertical_barriers:
        if former_point_x == chosen_point_x == vertical_barrier[0]:
            if not (max(chosen_point_y, former_point_y) < vertical_barrier[1] or min(chosen_point_y, former_point_y) > vertical_barrier[2]):
                return 1
        end1 = [vertical_barrier[0], vertical_barrier[1]]
        end2 = [vertical_barrier[0], vertical_barrier[2]]

        tensor = np.array([[end1[0] - former_point_x, end2[0] - former_point_x], [end1[1] - former_point_y, end2[1] - former_point_y]])
        try:
            alpha, beta = np.linalg.solve(tensor, tensor_test)
            if alpha[0] >= 0 and beta[0] >= 0:
                if min(chosen_point_x, former_point_x) <= vertical_barrier[0] <= max(chosen_point_x, former_point_x):
                    return 1
        except np.linalg.LinAlgError:
            continue

    for horizontal_barrier in horizontal_barriers:
        if former_point_y == chosen_point_y == horizontal_barrier[0]:
            if not (max(chosen_point_x, former_point_x) < horizontal_barrier[1] or min(chosen_point_x, former_point_x) > horizontal_barrier[2]):
                return 1
        end1 = [horizontal_barrier[1], horizontal_barrier[0]]
        end2 = [horizontal_barrier[2], horizontal_barrier[0]]

        tensor = np.array([[end1[0] - former_point_x, end2[0] - former_point_x], [end1[1] - former_point_y, end2[1] - former_point_y]])
        try:
            alpha, beta = np.linalg.solve(tensor, tensor_test)
            if alpha[0] >= 0 and beta[0] >= 0:
                if min(chosen_point_y, former_point_y) <= horizontal_barrier[0] <= max(chosen_point_y, former_point_y):
                    return 1
        except np.linalg.LinAlgError:
            continue

    return 0


def on_barrier(x, y, env):
    for hb in env["Horizontal Barriers"]:
        if y == hb[0] and hb[1] <= x <= hb[2]:
            return True
    for vb in env["Vertical Barriers"]:
        if x == vb[0] and vb[1] <= y <= vb[2]:
            return True
    return False


def astar(start, goal, env, grid_w=50, grid_h=30, open_recorder=None):
    start = tuple(start)
    goal = tuple(goal)

    if on_barrier(goal[0], goal[1], env):
        return None, 0, 0

    def h(pos):
        return math.sqrt((pos[0] - goal[0])**2+ (pos[1] - goal[1])**2)

    def in_bounds(x, y):
        return 0 <= x <= grid_w and 0 <= y <= grid_h

    operation_cost=0
    open_set = [(h(start),0,start)]
    came_from = {}
    g_score = {start: 0}
    closed = set()

    while open_set:
        _,_,cur= heapq.heappop(open_set)
        if cur in closed:
            continue
        closed.add(cur)
        operation_cost += 1 # 由于每一次pop都会产生f-cost与neighbors的计算，operation cost只统计pop的次数

        if cur == goal:
            path = [list(cur)]
            while cur in came_from:
                cur = came_from[cur]
                path.append(list(cur))
            path.reverse()
            storage_cost = len(g_score)
            return path, operation_cost, storage_cost

        for dx, dy in NEIGHBORS:
            nx, ny = cur[0]+dx, cur[1]+dy
            nb = (nx, ny)
            if not in_bounds(nx, ny) or nb in closed or on_barrier(nx, ny, env):
                continue

            gt = g_score[cur] + math.sqrt(dx ** 2 + dy ** 2)
            if nb not in g_score or gt < g_score[nb]:
                came_from[nb] = cur
                g_score[nb] = gt
                heapq.heappush(open_set, (gt + h(nb), gt,nb))
                if open_recorder is not None:
                    open_recorder.add(nb)



    storage_cost = len(g_score)
    return None, operation_cost, storage_cost

def map_features(env, start, goal):

    hb=env["Horizontal Barriers"]
    vb=env["Vertical Barriers"]

    obstacles=0
    for h in hb:
        obstacles+=(h[2]-h[1]+1)
    for v in vb:
        obstacles+=(v[2]-v[1]+1)

    rho = obstacles / 1500
    D = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
    return rho, D


def adaptive_params(env, start, goal):
    """自适应计算 α、β"""
    RHO_REF = 0.15
    alpha0 = 1.5;beta0 = 1.0
    D_REF = 78
    rho, D = map_features(env, start, goal)
    alpha = alpha0 * (D / D_REF)
    beta  = beta0 * (rho / RHO_REF)
    alpha = max(1.5, min(2.0, alpha))
    beta  = max(0.75, min(1.0, beta))
    return alpha, beta

def llm_astar(start, goal, env, waypoints=None, grid_w=50, grid_h=30, open_recorder=None):

    start = tuple(start)
    goal = tuple(goal)

    alpha,beta = adaptive_params(env, start, goal)

    targets = []
    if waypoints:
        for wp in waypoints:
            w = (int(wp[0]), int(wp[1]))
            if w == start or w == goal:
                continue
            if not (0 <= w[0] <= grid_w and 0 <= w[1] <= grid_h):
                continue
            if on_barrier(w[0], w[1], env):
                continue
            if w not in targets:
                targets.append(w)
    targets.append(goal)

    if on_barrier(goal[0], goal[1], env):
        return None, 0, 0

    t_idx = [0]

    def h_goal(pos):
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]) + (math.sqrt(2) - 2) * min(abs(pos[0] - goal[0]),abs(pos[1] - goal[1]))

    def h_target(pos):
        t = targets[t_idx[0]]
        return abs(pos[0] - t[0]) + abs(pos[1] - t[1])

    def in_bounds(x, y):
        return 0 <= x <= grid_w and 0 <= y <= grid_h

    operation_cost = 0
    open_set = [(alpha*h_goal(start) + beta*h_target(start), 0, start)]
    came_from = {}
    g_score = {start: 0}
    closed = set()

    while open_set:
        _, _, cur = heapq.heappop(open_set)
        if cur in closed:
            continue
        closed.add(cur)
        operation_cost += 1

        if cur == goal:
            path = [list(cur)]
            while cur in came_from:
                cur = came_from[cur]
                path.append(list(cur))
            path.reverse()
            storage_cost = len(g_score)
            return path, operation_cost, storage_cost

        for dx, dy in NEIGHBORS:
            nx, ny = cur[0] + dx, cur[1] + dy
            nb = (nx, ny)
            if not in_bounds(nx, ny):
                continue

            # 到达当前 waypoint：切到下一个目标并重建堆（对应 repo 的 _update_target / _update_queue）
            if targets[t_idx[0]] != goal and nb == targets[t_idx[0]]:
                t_idx[0] += 1
                rebuilt = []
                while open_set:
                    _, g, node = heapq.heappop(open_set)
                    heapq.heappush(rebuilt, (g + alpha*h_goal(node) + beta*h_target(node), g, node))
                open_set = rebuilt

            if nb in closed or on_barrier(nx, ny, env):
                continue

            gt = g_score[cur] + abs(dx)+abs(dy)
            if nb not in g_score or gt < g_score[nb]:
                came_from[nb] = cur
                g_score[nb] = gt
                heapq.heappush(open_set, (gt + alpha*h_goal(nb) + beta*h_target(nb), gt, nb))
                if open_recorder is not None:
                    open_recorder.add(nb)

    storage_cost = len(g_score)
    return None, operation_cost, storage_cost


# ─── Main ──────────────────────────────────────────────────────────

def run(env, full_waypoints, query_time=0.0, task_profile=None):
    """评估 LDNN-A*。

    query_time   : Task.operate() 返回的 time，作为 LDNN 的 Query time。
    task_profile : 统计 Task.operate() 阶段的 Profile（CPU 时间与峰值内存），
                   使 LDNN 的指标覆盖端到端流程 (Task.operate + LDNN-A*)。
    """
    start=env["Start Point"]
    goal=env["Goal Point"]

    if (isinstance(full_waypoints, (list, tuple)) and len(full_waypoints) == 2
            and all(isinstance(value, (int, float)) for value in full_waypoints)):
        candidate_waypoints = [full_waypoints]
    elif isinstance(full_waypoints, (list, tuple)):
        candidate_waypoints = full_waypoints
    else:
        candidate_waypoints = []

    valid_waypoints = []
    for waypoint in candidate_waypoints:
        if (isinstance(waypoint, (list, tuple)) and len(waypoint) == 2
                and all(isinstance(value, (int, float)) for value in waypoint)):
            point = [int(waypoint[0]), int(waypoint[1])]
            if point not in valid_waypoints:
                valid_waypoints.append(point)
        else:
            print(f"Warning: ignoring malformed waypoint: {waypoint!r}")

    full_waypoints = [list(start)] + [
        wp for wp in valid_waypoints
        if wp != start and wp != goal and not on_barrier(wp[0], wp[1], env)
    ] + [list(goal)]

    # ── A* with waypoints ──
    with Profile() as ldnn_search_profile:
        wp_path, wp_op, wp_storage = llm_astar(start, goal, env, waypoints=full_waypoints)

    # 基线 A* Direct（用于 OP/SC/PL 对比）
    direct_path, d_op, d_storage = astar(start, goal, env)

    # LDNN 端到端指标 = Task.operate() 阶段 + LDNN-A* 搜索阶段
    task_cpu = task_profile.cpu_time if task_profile is not None else 0.0
    ldnn_cpu = task_cpu + ldnn_search_profile.cpu_time
    if task_profile is not None:
        ldnn_peak = max(0, max(task_profile.peak_memory_bytes,
                               ldnn_search_profile.peak_memory_bytes)
                        - task_profile.start_memory_bytes) / (1024 * 1024)
    else:
        ldnn_peak = ldnn_search_profile.peak_delta_memory_mb
    task_wall = task_profile.wall_time if task_profile is not None else 0.0
    ldnn_wall = task_wall + ldnn_search_profile.wall_time

    lines = [
        f"Start {list(start)} -> Goal {list(goal)}",
        "LDNN:",
        f"    CPU time    = {ldnn_cpu:.4f} s",
        f"    Peak memory = {ldnn_peak:.2f} MB",
        f"    Query time  = {query_time:.4f} s",
        f"    Wall Clock  = {ldnn_wall:.4f} s",
        "",
    ]
    with open(PATH, "a", encoding="utf-8") as f:
        print(file=f)
        for line in lines:
            print(line, file=f)
    print(f"Start {list(start)} -> Goal {list(goal)}  CPU={ldnn_cpu:.4f}s  Peak={ldnn_peak:.2f}MB  Query={query_time:.4f}s  Wall={ldnn_wall:.4f}s", flush=True)

    # ── OP / SC / PL vs A* Direct 写入 result/ablation.txt ──
    def _path_len(path):
        if not path:
            return 0.0
        return sum(math.sqrt((path[i][0] - path[i - 1][0]) ** 2 + (path[i][1] - path[i - 1][1]) ** 2)
                   for i in range(1, len(path)))

    d_len = _path_len(direct_path)
    w_len = _path_len(wp_path)
    lines = [f"Waypoints: {full_waypoints}", "A* Direct:"]
    if direct_path:
        lines += [
            f"    point-count={len(direct_path)} pts\t\tlength={d_len:.2f}",
            f"    operation cost   = {d_op}",
            f"    storage cost     = {d_storage}",
            f"    Path: {direct_path}",
        ]
    else:
        lines.append(f"    Result: NO PATH (op={d_op}, storage={d_storage})")
    lines.append("LDNN-A*:")
    if wp_path:
        lines += [
            f"    point-count={len(wp_path)} pts\t\tlength={w_len:.2f}",
            f"    operation cost        = {wp_op}",
            f"    storage cost          = {wp_storage}",
            f"    Path: {wp_path}",
        ]
        op_pct = (wp_op / d_op * 100) if d_op > 0 else float("nan")
        sc_pct = (wp_storage / d_storage * 100) if d_storage > 0 else float("nan")
        pl_pct = (w_len / d_len * 100) if d_len > 0 else float("nan")
        lines.append(f"  vs A* Direct:     OP {op_pct:.1f}%   SC {sc_pct:.1f}%   PL {pl_pct:.1f}%")
    else:
        lines.append("    Result: FAILED")
    lines.append("")
    with open(ABLATION_PATH, "a", encoding="utf-8") as f:
        print(file=f)
        for line in lines:
            print(line, file=f)

