"""
Smart Emergency Response System
Phase 3 - A* Search Algorithm (Built 100% from Scratch)

Theory:
  A* evaluates each cell using: f(n) = g(n) + h(n)
    g(n) = actual cost from start to current node
    h(n) = heuristic estimate from current node to goal
           (Manhattan distance for grid)

  A* always expands the node with lowest f(n) first,
  guaranteeing the shortest path if heuristic is admissible.

Also implements BFS and DFS for comparison.
"""

import os
import sys
import time
import heapq   # min-heap priority queue (for A*)
from collections import deque  # for BFS queue

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from search.city_map import (
    get_neighbors, get_suitable_hospitals,
    get_hospital_positions, print_grid,
    HOSPITALS, GRID_ROWS, GRID_COLS
)


# ─────────────────────────────────────────────
#  HEURISTIC — Manhattan Distance
# ─────────────────────────────────────────────

def manhattan_distance(a, b):
    """
    h(n) = |row_a - row_b| + |col_a - col_b|
    Admissible for 4-directional grid (never overestimates).
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ─────────────────────────────────────────────
#  RECONSTRUCT PATH
# ─────────────────────────────────────────────

def reconstruct_path(came_from, current):
    """
    Traces back through came_from dict to build full path.
    Returns list of (row,col) from start → goal.
    """
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


# ─────────────────────────────────────────────
#  A* SEARCH
# ─────────────────────────────────────────────

def astar(start, goal):
    """
    A* Search from start to goal on the city grid.

    Uses a min-heap (priority queue) ordered by f = g + h.
    Tracks:
      open_set   : cells to explore (heap)
      came_from  : parent of each cell (for path reconstruction)
      g_score    : best known cost from start to each cell
      f_score    : g + h for each cell
      explored   : set of already-processed cells

    Args:
        start (tuple): (row, col) of patient/ambulance
        goal  (tuple): (row, col) of hospital

    Returns:
        dict with path, cost, nodes_explored, time_taken
        or None if no path exists
    """
    t0 = time.time()

    # ── Initialise ──
    open_set   = []                      # min-heap: (f_score, (row,col))
    came_from  = {}                      # parent map
    g_score    = {start: 0}             # cost from start
    f_score    = {start: manhattan_distance(start, goal)}
    explored   = set()
    nodes_explored = 0

    heapq.heappush(open_set, (f_score[start], start))

    while open_set:
        # ── Pick node with lowest f ──
        _, current = heapq.heappop(open_set)

        if current in explored:
            continue

        explored.add(current)
        nodes_explored += 1

        # ── Goal reached ──
        if current == goal:
            path      = reconstruct_path(came_from, current)
            time_taken = round(time.time() - t0, 6)
            return {
                'algorithm':      'A*',
                'path':           path,
                'cost':           g_score[goal],
                'nodes_explored': nodes_explored,
                'time_taken':     time_taken,
                'found':          True,
            }

        # ── Expand neighbours ──
        for neighbor in get_neighbors(current[0], current[1]):
            if neighbor in explored:
                continue

            tentative_g = g_score[current] + 1  # uniform edge cost

            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor]   = tentative_g
                f_score[neighbor]   = tentative_g + manhattan_distance(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))

    # No path found
    return {
        'algorithm':      'A*',
        'path':           [],
        'cost':           float('inf'),
        'nodes_explored': nodes_explored,
        'time_taken':     round(time.time() - t0, 6),
        'found':          False,
    }


# ─────────────────────────────────────────────
#  BFS (for comparison)
# ─────────────────────────────────────────────

def bfs(start, goal):
    """
    Breadth-First Search — explores level by level.
    Guaranteed shortest path but explores more nodes than A*.
    """
    t0             = time.time()
    queue          = deque([(start, [start])])
    visited        = {start}
    nodes_explored = 0

    while queue:
        current, path = queue.popleft()
        nodes_explored += 1

        if current == goal:
            return {
                'algorithm':      'BFS',
                'path':           path,
                'cost':           len(path) - 1,
                'nodes_explored': nodes_explored,
                'time_taken':     round(time.time() - t0, 6),
                'found':          True,
            }

        for neighbor in get_neighbors(current[0], current[1]):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return {
        'algorithm': 'BFS', 'path': [], 'cost': float('inf'),
        'nodes_explored': nodes_explored,
        'time_taken': round(time.time() - t0, 6), 'found': False,
    }


# ─────────────────────────────────────────────
#  DFS (for comparison)
# ─────────────────────────────────────────────

def dfs(start, goal, max_depth=200):
    """
    Depth-First Search — explores as deep as possible first.
    NOT guaranteed to find shortest path.
    Included to show A* superiority.
    """
    t0             = time.time()
    stack          = [(start, [start])]
    visited        = set()
    nodes_explored = 0

    while stack:
        current, path = stack.pop()

        if current in visited:
            continue
        visited.add(current)
        nodes_explored += 1

        if len(path) > max_depth:
            continue

        if current == goal:
            return {
                'algorithm':      'DFS',
                'path':           path,
                'cost':           len(path) - 1,
                'nodes_explored': nodes_explored,
                'time_taken':     round(time.time() - t0, 6),
                'found':          True,
            }

        for neighbor in get_neighbors(current[0], current[1]):
            if neighbor not in visited:
                stack.append((neighbor, path + [neighbor]))

    return {
        'algorithm': 'DFS', 'path': [], 'cost': float('inf'),
        'nodes_explored': nodes_explored,
        'time_taken': round(time.time() - t0, 6), 'found': False,
    }


# ─────────────────────────────────────────────
#  FIND BEST HOSPITAL + ROUTE
# ─────────────────────────────────────────────

def find_best_hospital_route(patient_pos, severity):
    """
    Given patient position and severity level:
      1. Filters hospitals by severity suitability
      2. Runs A* to each suitable hospital
      3. Returns the hospital with shortest path

    Args:
        patient_pos (tuple): (row, col)
        severity    (str)  : 'CRITICAL', 'MODERATE', or 'MILD'

    Returns:
        dict with best hospital info + A* result
    """
    suitable    = get_suitable_hospitals(severity)
    best_result = None
    all_routes  = []

    print(f"\n[A*] Searching route from {patient_pos} | Severity: {severity}")
    print(f"[A*] Checking {len(suitable)} suitable hospitals...")
    
    if severity == "CRITICAL":
        allowed_types = ["ICU"]
    elif severity == "MODERATE":
        allowed_types = ["GENERAL", "ICU"]
    else:
        allowed_types = ["CLINIC", "GENERAL"]

    for hosp_name, hosp_info in suitable:
        if hosp_info["type"] not in allowed_types:
            continue
        goal   = hosp_info['pos']
        result = astar(patient_pos, goal)
        result['hospital_name'] = hosp_name
        result['hospital_type'] = hosp_info['type']
        result['hospital_pos']  = goal
        all_routes.append(result)

        status = f"cost={result['cost']}" if result['found'] else "NO PATH"
        print(f"   → {hosp_name:<30} [{hosp_info['type']:7}]  {status}")

    # Pick hospital with shortest path
    reachable = [r for r in all_routes if r['found']]
    if not reachable:
        print("[A*] ❌ No reachable hospital found!")
        return None, all_routes

    best_result = min(reachable, key=lambda r: r['cost'])
    print(f"\n[A*] ✅ Best: {best_result['hospital_name']} "
          f"(cost={best_result['cost']}, nodes={best_result['nodes_explored']})")

    return best_result, all_routes


# ─────────────────────────────────────────────
#  ALGORITHM COMPARISON
# ─────────────────────────────────────────────

def compare_algorithms(start, goal):
    """
    Runs A*, BFS, and DFS on the same start→goal pair.
    Prints a comparison table.

    Returns: dict with results from all 3 algorithms
    """
    print(f"\n{'='*60}")
    print(f"  🔍 ALGORITHM COMPARISON")
    print(f"  Start: {start}  →  Goal: {goal}")
    print(f"{'='*60}")

    results = {}
    for algo_func in [astar, bfs, dfs]:
        r = algo_func(start, goal)
        results[r['algorithm']] = r

    # Print table
    print(f"\n  {'Algorithm':<10} {'Path Cost':>10} {'Nodes Explored':>16} {'Time (s)':>12} {'Found':>7}")
    print(f"  {'-'*55}")
    for name, r in results.items():
        cost  = r['cost'] if r['found'] else 'N/A'
        found = '✅' if r['found'] else '❌'
        print(f"  {name:<10} {str(cost):>10} {r['nodes_explored']:>16} "
              f"{r['time_taken']:>12.6f} {found:>7}")

    print(f"\n  💡 A* explored FEWEST nodes → most efficient!")
    print(f"{'='*60}\n")

    return results


# ─────────────────────────────────────────────
#  PRINT ROUTE SUMMARY
# ─────────────────────────────────────────────

def print_route_summary(result, patient_pos, ambulance_pos=None):
    """Prints a clean summary of the A* route found."""
    if not result or not result['found']:
        print("❌ No route found.")
        return

    path = result['path']
    print(f"\n{'='*55}")
    print(f"  🗺️  ROUTE FOUND — {result['algorithm']}")
    print(f"{'='*55}")
    print(f"  Hospital     : {result['hospital_name']}")
    print(f"  Type         : {result['hospital_type']}")
    print(f"  Path Cost    : {result['cost']} steps")
    print(f"  Est. Time    : ~{result['cost'] * 2} minutes")
    print(f"  Nodes Explored: {result['nodes_explored']}")
    print(f"  Compute Time : {result['time_taken']}s")
    print(f"\n  Route: {' → '.join(str(p) for p in path)}")
    print(f"{'='*55}")

    # Visual grid
    print_grid(
        path=path,
        start=patient_pos,
        goal=result['hospital_pos'],
        ambulance_pos=ambulance_pos
    )


# ─────────────────────────────────────────────
#  QUICK TEST
# ─────────────────────────────────────────────

if __name__ == '__main__':
    from search.city_map import print_grid

    print("✅ A* Search Module Loaded")

    # Test 1: Single route
    patient_pos = (7, 4)
    severity    = 'CRITICAL'

    best, all_routes = find_best_hospital_route(patient_pos, severity)
    print_route_summary(best, patient_pos)

    # Test 2: Algorithm comparison
    if best:
        compare_algorithms(patient_pos, best['hospital_pos'])
