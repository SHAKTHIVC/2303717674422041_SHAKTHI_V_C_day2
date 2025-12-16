import json
import math
import heapq

# ======================================================
# BASIC GEOMETRY
# ======================================================

def die_center(corners):
    return (
        sum(p[0] for p in corners) / 4.0,
        sum(p[1] for p in corners) / 4.0
    )

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# ======================================================
# ORIENTATION (MILESTONE 3)
# ======================================================

def die_orientation(corners):
    p0 = corners[0]
    p1 = corners[1]
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 360

def rotation_90_diff(a, b):
    diff = abs(a - b) % 90
    return min(diff, 90 - diff)


# ======================================================
# MOTION PHYSICS (STOP–MOVE–STOP)
# ======================================================

def accel_time(dist, vmax, amax):
    if dist <= 0:
        return 0.0
    if amax == 0:
        return dist / vmax

    t_acc = vmax / amax
    d_acc = 0.5 * amax * t_acc * t_acc

    if dist >= 2 * d_acc:
        return 2 * t_acc + (dist - 2 * d_acc) / vmax
    else:
        return 2 * math.sqrt(dist / amax)


# ======================================================
# FORBIDDEN ZONE CHECK
# ======================================================

def point_inside_rect(p, rect):
    x, y = p
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2

def segment_blocked(p1, p2, obstacles):
    EPS = 1e-7

    for ox1, oy1, ox2, oy2 in obstacles:
        # shrink rectangle so touching boundary is allowed
        rx1, ry1 = ox1 + EPS, oy1 + EPS
        rx2, ry2 = ox2 - EPS, oy2 - EPS

        # bounding box reject
        if max(p1[0], p2[0]) < rx1 or min(p1[0], p2[0]) > rx2:
            continue
        if max(p1[1], p2[1]) < ry1 or min(p1[1], p2[1]) > ry2:
            continue

        # if either endpoint is inside → blocked
        if point_inside_rect(p1, (rx1, ry1, rx2, ry2)) or \
           point_inside_rect(p2, (rx1, ry1, rx2, ry2)):
            return True

        # segment intersection test
        def ccw(A, B, C):
            return (C[1]-A[1])*(B[0]-A[0]) > (B[1]-A[1])*(C[0]-A[0])

        def intersect(A, B, C, D):
            return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

        c1 = (rx1, ry1)
        c2 = (rx2, ry1)
        c3 = (rx2, ry2)
        c4 = (rx1, ry2)

        if intersect(p1, p2, c1, c2): return True
        if intersect(p1, p2, c2, c3): return True
        if intersect(p1, p2, c3, c4): return True
        if intersect(p1, p2, c4, c1): return True

    return False


# ======================================================
# BUILD SAFE NODES (VISIBILITY POINTS)
# ======================================================

def build_safe_nodes(obstacles, wafer_radius):
    nodes = []
    margin = 1e-3

    for ox1, oy1, ox2, oy2 in obstacles:
        corners = [
            (ox1 - margin, oy1 - margin),
            (ox2 + margin, oy1 - margin),
            (ox2 + margin, oy2 + margin),
            (ox1 - margin, oy2 + margin),
        ]
        for p in corners:
            if math.hypot(p[0], p[1]) <= wafer_radius:
                nodes.append(p)

    return nodes


# ======================================================
# SHORTEST SAFE PATH (HER CORE LOGIC)
# ======================================================

def find_safe_path(start, end, nodes, obstacles):
    # If direct path is safe, return immediately
    if not segment_blocked(start, end, obstacles):
        return [start, end]

    all_nodes = [start, end] + nodes
    n = len(all_nodes)

    # Build visibility graph lazily
    neighbors = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            if not segment_blocked(all_nodes[i], all_nodes[j], obstacles):
                d = distance(all_nodes[i], all_nodes[j])
                neighbors[i].append((j, d))
                neighbors[j].append((i, d))

    # ---------- A* SEARCH ----------
    def heuristic(i):
        return distance(all_nodes[i], end)

    open_set = []
    heapq.heappush(open_set, (heuristic(0), 0))

    g_score = [float("inf")] * n
    parent = [-1] * n
    g_score[0] = 0.0

    closed = set()

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == 1:  # reached end
            break

        if current in closed:
            continue
        closed.add(current)

        for nxt, w in neighbors[current]:
            tentative_g = g_score[current] + w
            if tentative_g < g_score[nxt]:
                g_score[nxt] = tentative_g
                parent[nxt] = current
                f = tentative_g + heuristic(nxt)
                heapq.heappush(open_set, (f, nxt))

    # Reconstruct path
    path = []
    cur = 1
    while cur != -1:
        path.append(all_nodes[cur])
        cur = parent[cur]

    return path[::-1]


def movement_time_from_path(path, stage_v, stage_a):
    t = 0.0
    for i in range(len(path)-1):
        t += accel_time(distance(path[i], path[i+1]), stage_v, stage_a)
    return t


# ======================================================
# STEP COST (ALL MILESTONES)
# ======================================================

def step_cost(p1, a1, p2, a2,
              nodes, obstacles,
              stage_v, stage_a,
              cam_v, cam_a):

    path = find_safe_path(p1, p2, nodes, obstacles)
    t_move = movement_time_from_path(path, stage_v, stage_a)
    t_rot = accel_time(rotation_90_diff(a1, a2), cam_v, cam_a)

    return max(t_move, t_rot), path


# ======================================================
# SOLVER
# ======================================================

def solve(input_file, output_file):
    data = json.load(open(input_file))

    # -------------------- INITIAL STATE --------------------
    start_pos = tuple(data["InitialPosition"])
    start_angle = data.get("InitialAngle", 0.0)

    SV = data["StageVelocity"]
    SA = data["StageAcceleration"]
    CV = data.get("CameraVelocity", 0.0)
    CA = data.get("CameraAcceleration", 0.0)

    wafer_radius = data["WaferDiameter"] / 2.0

    # -------------------- FORBIDDEN ZONES --------------------
    obstacles = []
    for z in data.get("ForbiddenZones", []):
        x1, y1 = z["BottomLeft"]
        x2, y2 = z["TopRight"]
        obstacles.append((
            min(x1, x2),
            min(y1, y2),
            max(x1, x2),
            max(y1, y2)
        ))

    # -------------------- SAFE NODES --------------------
    safe_nodes = build_safe_nodes(obstacles, wafer_radius)

    # -------------------- DIES + ANGLES --------------------
    dies = []
    angles = {}
    for d in data["Dies"]:
        c = die_center(d["Corners"])
        a = die_orientation(d["Corners"])
        dies.append(c)
        angles[(round(c[0], 4), round(c[1], 4))] = a

    # -------------------- GREEDY + 2-STEP LOOKAHEAD --------------------
    remaining = dies[:]
    curr_pos = start_pos
    curr_angle = start_angle

    total_time = 0.0
    output_path = [[curr_pos[0], curr_pos[1]]]

    while remaining:
        best_die = None
        best_path = None
        best_score = float("inf")
        best_step_cost = None

        for d1 in remaining:
            a1 = angles[(round(d1[0], 4), round(d1[1], 4))]

            # ---- Step 1 cost: current -> d1
            cost1, path1 = step_cost(
                curr_pos, curr_angle,
                d1, a1,
                safe_nodes, obstacles,
                SV, SA, CV, CA
            )

            # ---- Step 2 lookahead: d1 -> best next
            min_future_cost = 0.0
            future_dies = [d for d in remaining if d != d1]

            if future_dies:
                min_future_cost = float("inf")
                for d2 in future_dies:
                    a2 = angles[(round(d2[0], 4), round(d2[1], 4))]
                    c2, _ = step_cost(
                        d1, a1,
                        d2, a2,
                        safe_nodes, obstacles,
                        SV, SA, CV, CA
                    )
                    if c2 < min_future_cost:
                        min_future_cost = c2
            else:
                min_future_cost = 0.0

            # ---- Combined score (current + future)
            total_score = cost1 + min_future_cost

            if total_score < best_score:
                best_score = total_score
                best_die = d1
                best_path = path1
                best_step_cost = cost1

        # ---- Commit best move
        total_time += best_step_cost
        for p in best_path[1:]:
            output_path.append([p[0], p[1]])

        curr_pos = best_die
        curr_angle = angles[(round(best_die[0], 4), round(best_die[1], 4))]
        remaining.remove(best_die)

    # -------------------- OUTPUT --------------------
    json.dump(
        {
            "TotalTime": round(total_time, 3),
            "Path": output_path
        },
        open(output_file, "w"),
        indent=2
    )



solve(
    r"C:\Users\kla_user\Desktop\Shakthi_KLA_Hackathon\TestCases\Milestone4\Input_Milestone4_Testcase2.json",
    r"C:\Users\kla_user\Desktop\Shakthi_KLA_Hackathon\TestCases\Milestone4\TestCase_4_2.json"
)
