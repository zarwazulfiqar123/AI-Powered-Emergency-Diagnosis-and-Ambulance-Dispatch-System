"""
Smart Emergency Response System
Phase 3 - City Grid Map

Defines a 10x10 city grid where:
  0 = Open road (traversable)
  1 = Blocked (building / wall)
  H = Hospital (destination)
  A = Ambulance start position
  P = Patient location

Hospitals have types:
  ICU      → handles CRITICAL patients
  GENERAL  → handles MODERATE patients
  CLINIC   → handles MILD patients
"""

# ─────────────────────────────────────────────
#  GRID CONFIGURATION
# ─────────────────────────────────────────────

GRID_ROWS = 10
GRID_COLS = 10

# 0 = road, 1 = blocked
# H positions are marked separately
BASE_GRID = [
    [0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
    [1, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
]

# ─────────────────────────────────────────────
#  HOSPITAL DEFINITIONS
# ─────────────────────────────────────────────

HOSPITALS = {
    'City ICU Hospital':      {'pos': (0, 9), 'type': 'ICU',     'capacity': 10},
    'Central General Hosp':   {'pos': (4, 0), 'type': 'GENERAL', 'capacity': 15},
    'East Medical Centre':    {'pos': (9, 5), 'type': 'ICU',     'capacity': 8},
    'North Clinic':           {'pos': (0, 3), 'type': 'CLINIC',  'capacity': 20},
    'South General Hosp':     {'pos': (9, 9), 'type': 'GENERAL', 'capacity': 12},
    'West Emergency Centre':  {'pos': (5, 0), 'type': 'ICU',     'capacity': 6},
}

# Severity → which hospital types are acceptable
SEVERITY_HOSPITAL_MAP = {
    'CRITICAL': ['ICU'],
    'MODERATE': ['ICU', 'GENERAL'],
    'MILD':     ['ICU', 'GENERAL', 'CLINIC'],
}

# ─────────────────────────────────────────────
#  AMBULANCE START POSITIONS
# ─────────────────────────────────────────────

AMBULANCES = {
    'AMB-01': {'pos': (2, 2), 'available': True},
    'AMB-02': {'pos': (7, 4), 'available': True},
    'AMB-03': {'pos': (5, 8), 'available': True},
    'AMB-04': {'pos': (1, 7), 'available': True},
}

# ─────────────────────────────────────────────
#  GRID HELPERS
# ─────────────────────────────────────────────

def get_hospital_positions():
    """Returns dict of {(row,col): hospital_name}"""
    return {info['pos']: name for name, info in HOSPITALS.items()}

def get_ambulance_positions():
    """Returns dict of {(row,col): ambulance_id}"""
    return {info['pos']: amb_id for amb_id, info in AMBULANCES.items()}

def is_walkable(row, col):
    """Returns True if cell is within bounds and not blocked."""
    if row < 0 or row >= GRID_ROWS or col < 0 or col >= GRID_COLS:
        return False
    hosp_positions = get_hospital_positions()
    if (row, col) in hosp_positions:
        return True   # hospitals are walkable (destination)
    return BASE_GRID[row][col] == 0

def get_neighbors(row, col):
    """
    Returns list of valid (row, col) neighbors (4-directional: up/down/left/right).
    Diagonal movement not allowed (city grid roads).
    """
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
    neighbors  = []
    for dr, dc in directions:
        nr, nc = row + dr, col + dc
        if is_walkable(nr, nc):
            neighbors.append((nr, nc))
    return neighbors

def get_suitable_hospitals(severity):
    """
    Returns list of hospitals that can handle this severity level.
    Sorted by type priority (ICU first for CRITICAL).
    """
    acceptable_types = SEVERITY_HOSPITAL_MAP.get(severity, ['ICU', 'GENERAL', 'CLINIC'])
    suitable = [
        (name, info) for name, info in HOSPITALS.items()
        if info['type'] in acceptable_types
    ]
    return suitable

def print_grid(path=None, start=None, goal=None, ambulance_pos=None):
    """
    Prints the city grid to terminal with:
      █ = blocked cell
      · = open road
      * = path taken by A*
      S = start (patient location)
      G = goal (hospital)
      H = other hospitals
      @ = ambulance positions

    Args:
        path         : list of (row,col) tuples forming the route
        start        : (row,col) patient position
        goal         : (row,col) hospital position
        ambulance_pos: (row,col) ambulance start
    """
    path_set      = set(path) if path else set()
    hosp_pos      = get_hospital_positions()
    amb_pos_map   = get_ambulance_positions()

    print("\n  City Grid Map (10×10)")
    print("  " + "─" * (GRID_COLS * 3 + 1))

    for r in range(GRID_ROWS):
        row_str = "  |"
        for c in range(GRID_COLS):
            pos = (r, c)

            if pos == start:
                cell = " P "       # Patient
            elif pos == goal:
                cell = " G "       # Goal hospital
            elif pos in hosp_pos:
                cell = " H "       # Other hospital
            elif ambulance_pos and pos == ambulance_pos:
                cell = " @ "       # Ambulance
            elif pos in path_set:
                cell = " * "       # Path
            elif BASE_GRID[r][c] == 1:
                cell = "███"       # Blocked
            else:
                cell = " · "       # Open road

            row_str += cell
        row_str += "|"
        print(row_str)

    print("  " + "─" * (GRID_COLS * 3 + 1))
    print("  Legend: P=Patient  G=Goal Hospital  H=Hospital  @=Ambulance  *=Path  ███=Blocked")


# ─────────────────────────────────────────────
#  QUICK TEST
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("✅ City Map Loaded")
    print(f"   Grid size   : {GRID_ROWS}×{GRID_COLS}")
    print(f"   Hospitals   : {len(HOSPITALS)}")
    print(f"   Ambulances  : {len(AMBULANCES)}")
    print()

    # Print blank grid
    print_grid()

    # Show hospitals
    print("\n  Hospitals:")
    for name, info in HOSPITALS.items():
        print(f"    {info['pos']}  [{info['type']:7}]  {name}")

    # Show ambulances
    print("\n  Ambulances:")
    for amb_id, info in AMBULANCES.items():
        print(f"    {info['pos']}  {amb_id}")
