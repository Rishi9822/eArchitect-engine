"""
Centralized configuration for the eArchitect Geometry Engine.

All architectural constants, environment-driven settings, and
room-type defaults live here.  No magic numbers should appear
anywhere else in the codebase.

Environment variables (all optional):
    ENGINE_ALLOWED_ORIGINS  — comma-separated list of CORS origins
                              (default: local dev origins; "*" allows any origin
                              but never together with credentials)
    ENGINE_LOG_LEVEL        — logging level (default: INFO)
    ENGINE_VERSION          — semver string (default: 2.1.0)
    ENGINE_BUILD            — build identifier (default: git sha + UTC time)
    ENGINE_REQUEST_TIMEOUT_S — wall-clock limit per generate request (default: 90)
    ENGINE_MAX_CONCURRENT   — layouts computed at once (default: 4)
    ENGINE_HOST / ENGINE_PORT / ENGINE_RELOAD — only for `python -m app.main`
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# ─────────────────────────────────────────────
# UNIT CONVERSION
# ─────────────────────────────────────────────

SQ_FT_TO_SQ_M: float = 0.092903      # 1 sq ft in sq metres
SQ_M_TO_SQ_FT: float = 1.0 / SQ_FT_TO_SQ_M  # ~10.7639
FT_TO_M: float = 0.3048               # 1 foot in metres
M_TO_FT: float = 1.0 / FT_TO_M       # ~3.28084
M3_TO_CU_FT: float = (1.0 / FT_TO_M) ** 3  # ~35.3147 cu ft in 1 cubic metre
CU_FT_TO_M3: float = 1.0 / M3_TO_CU_FT

# ─────────────────────────────────────────────
# ENGINE METADATA
# ─────────────────────────────────────────────

ENGINE_VERSION: str = os.getenv("ENGINE_VERSION", "2.1.0")
ENGINE_NAME: str = "eArchitect Geometry Engine"
RULES_VERSION: str = "2.1.0"


def get_engine_build() -> str:
    """Return '<git_sha>+<utc_timestamp>' for build traceability."""
    import subprocess
    from datetime import datetime, timezone

    sha = "unknown"
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).strip() or "unknown"
    except Exception:
        pass
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{sha}+{ts}"


ENGINE_BUILD: str = os.getenv("ENGINE_BUILD") or get_engine_build()

# ─────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────

DEFAULT_ALLOWED_ORIGINS: List[str] = [
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:5173", "http://127.0.0.1:5173",
]


def get_allowed_origins() -> List[str]:
    raw = os.getenv("ENGINE_ALLOWED_ORIGINS")
    if raw is None or not raw.strip():
        return list(DEFAULT_ALLOWED_ORIGINS)
    if raw.strip() == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def _env_number(name: str, default: float, minimum: float) -> float:
    try:
        return max(minimum, float(os.getenv(name, default)))
    except ValueError:
        return default


REQUEST_TIMEOUT_S: float = _env_number("ENGINE_REQUEST_TIMEOUT_S", 90.0, 1.0)
MAX_CONCURRENT_LAYOUTS: int = int(_env_number("ENGINE_MAX_CONCURRENT", 4, 1))
# Processes that search for the other design options side by side (each about 100 MB).
# 0 or 1: one search after the other, in the server's own process.
_CORES = os.cpu_count() or 1
CONCEPT_WORKERS: int = int(_env_number("ENGINE_CONCEPT_WORKERS", min(3, _CORES - 1) if _CORES > 2 else 0, 0))

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

LOG_LEVEL: str = os.getenv("ENGINE_LOG_LEVEL", "INFO").upper()

# ─────────────────────────────────────────────
# WALL THICKNESSES (metres)
# ─────────────────────────────────────────────

EXTERIOR_WALL_THICKNESS: float = 0.2286   # 9 inches
INTERIOR_WALL_THICKNESS: float = 0.1143   # 4.5 inches

# ─────────────────────────────────────────────
# WALL EXTRACTION TOLERANCES
# ─────────────────────────────────────────────

SEGMENT_SNAP_TOLERANCE: float = 0.005     # 5 mm coordinate snap
MIN_WALL_LENGTH: float = 0.10             # Ignore wall segments < 10 cm
BOUNDARY_BUFFER: float = 0.05             # 5 cm buffer for boundary test
COLLINEAR_ANGLE_TOLERANCE: float = 2.0    # degrees — merge if bearing within this
COLLINEAR_GAP_TOLERANCE: float = 0.10     # metres — merge if gap < this

# ─────────────────────────────────────────────
# GEOMETRY TOLERANCES
# ─────────────────────────────────────────────

COORDINATE_SNAP: float = 0.001            # 1 mm snap for final output
MIN_POLYGON_AREA_SQM: float = 1.0         # Ignore polygon fragments < 1 sqm
DEAD_SPACE_MIN_AREA_SQM: float = 0.5      # Ignore dead space < 0.5 sqm

# ─────────────────────────────────────────────
# CORRIDOR PARAMETERS
# ─────────────────────────────────────────────

MIN_CORRIDOR_WIDTH_M: float = 1.0          # Minimum corridor width (metres)
PREFERRED_CORRIDOR_WIDTH_M: float = 1.2    # Preferred corridor width
MAX_CORRIDOR_WIDTH_M: float = 1.8          # Maximum corridor width
CORRIDOR_AREA_RATIO: float = 0.12          # Max fraction of buildable for corridor

# ─────────────────────────────────────────────
# BSP PARAMETERS
# ─────────────────────────────────────────────

MAX_BSP_DEPTH: int = 12                   # Guard against infinite recursion
MAX_ASPECT_RATIO: float = 4.0             # Reject splits producing > 4:1 rooms
MIN_SPLIT_RATIO: float = 0.25             # Never split closer than 25% from edge
MAX_SPLIT_RATIO: float = 0.75
BSP_RATIO_SEARCH_STEP: float = 0.05       # Step size when searching for best ratio
BSP_AREA_TOLERANCE: float = 0.4           # Min fraction of required area for leaf
MIN_HABITABLE_INSCRIBED_CIRCLE_DIAMETER_M: float = 2.4   # Min inscribed circle diameter for habitable rooms
ACUTE_CORNER_THRESHOLD_DEG: float = 60.0                 # Corners < 60° treated as acute slivers


# ─────────────────────────────────────────────
# ZONE DEFINITIONS
# ─────────────────────────────────────────────

ZONE_MAP: Dict[str, str] = {
    "living": "public",
    "dining": "public",
    "foyer": "public",
    "lobby": "public",
    "verandah": "public",
    "pooja": "public",
    "passage": "public",
    "corridor": "public",
    "staircase": "public",
    "bedroom": "private",
    "master_bedroom": "private",
    "study": "private",
    "dressing": "private",
    "kitchen": "service",
    "toilet": "service",
    "bathroom": "service",
    "utility": "service",
    "store": "service",
    "parking": "parking",
}

ZONE_ORDER: List[str] = ["public", "private", "service", "parking"]

ZONE_RATIOS: Dict[str, float] = {
    "public": 0.35,
    "private": 0.40,
    "service": 0.18,
    "parking": 0.07,
}

# ─────────────────────────────────────────────
# ROOM SIZE CAPS & PROGRAM SPECS (IN SQ METRES)
# ─────────────────────────────────────────────
MAX_GROUND_COVERAGE: float = float(os.getenv("MAX_GROUND_COVERAGE", "0.75"))

ROOM_PROGRAM_SPECS: Dict[str, Dict[str, float]] = {
    "living": {"min": 14.0, "preferred_min": 18.0, "preferred_max": 22.0, "max": 26.0, "min_width": 3.0, "max_aspect": 2.5},
    "dining": {"min": 8.0, "preferred_min": 10.0, "preferred_max": 12.0, "max": 14.0, "min_width": 2.4, "max_aspect": 2.5},
    "kitchen": {"min": 7.0, "preferred_min": 9.0, "preferred_max": 11.0, "max": 12.0, "min_width": 2.0, "max_aspect": 3.0},
    "master_bedroom": {"min": 12.0, "preferred_min": 14.0, "preferred_max": 16.0, "max": 18.0, "min_width": 2.8, "max_aspect": 2.5},
    "bedroom": {"min": 10.0, "preferred_min": 11.0, "preferred_max": 13.0, "max": 15.0, "min_width": 2.4, "max_aspect": 2.5},
    "attached_toilet": {"min": 3.5, "preferred_min": 4.0, "preferred_max": 4.0, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "common_toilet": {"min": 2.8, "preferred_min": 3.2, "preferred_max": 3.2, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "toilet": {"min": 2.8, "preferred_min": 3.2, "preferred_max": 4.0, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "bathroom": {"min": 2.8, "preferred_min": 3.2, "preferred_max": 4.0, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "passage": {"min": 1.2, "preferred_min": 2.0, "preferred_max": 8.0, "max": 25.0, "min_width": 1.0, "max_aspect": 15.0},
    "corridor": {"min": 1.2, "preferred_min": 2.0, "preferred_max": 8.0, "max": 25.0, "min_width": 1.0, "max_aspect": 15.0},
    "parking": {"min": 15.0, "preferred_min": 16.5, "preferred_max": 16.5, "max": 32.0, "min_width": 2.5, "max_aspect": 3.0},
    "foyer": {"min": 3.0, "preferred_min": 3.5, "preferred_max": 5.0, "max": 8.0, "min_width": 1.4, "max_aspect": 3.0},
    "utility": {"min": 3.0, "preferred_min": 3.5, "preferred_max": 5.0, "max": 8.0, "min_width": 1.2, "max_aspect": 3.5},
    "store": {"min": 1.5, "preferred_min": 3.0, "preferred_max": 5.0, "max": 8.0, "min_width": 0.9, "max_aspect": 3.5},
    "pooja": {"min": 2.0, "preferred_min": 2.5, "preferred_max": 3.0, "max": 5.0, "min_width": 1.1, "max_aspect": 2.5},
    "verandah": {"min": 1.5, "preferred_min": 3.0, "preferred_max": 15.0, "max": 25.0, "min_width": 1.0, "max_aspect": 8.0},
    "study": {"min": 8.0, "preferred_min": 8.5, "preferred_max": 10.0, "max": 11.5, "min_width": 2.4, "max_aspect": 2.5},
    "staircase": {"min": 5.8, "preferred_min": 6.5, "preferred_max": 8.0, "max": 12.0, "min_width": 2.0, "max_aspect": 3.5},
}

# ── Room-size preference ─────────────────────────────────────────────
# "generous" lets habitable and service rooms grow towards (and past) the
# standard maximum so that a house can use more of a large plot.  Toilets,
# parking, passages and the pooja room keep their standard sizes.
SPACIOUSNESS_FACTORS: Dict[str, float] = {"standard": 1.0, "generous": 1.3, "fill": 1.6}
# A study is a small room: it never grows.
ENLARGEABLE_ROOM_TYPES = frozenset({
    "living", "dining", "kitchen", "bedroom", "master_bedroom",
    "utility", "store", "foyer",
})

# The size these rooms are kept to when there is a choice (unless the user asks for more).
# A preference, not a limit: as a hard limit it cost rooms and layout options on uneven plots.
SIZE_CEILING_SQM: Dict[str, float] = {"living": 30.0, "kitchen": 15.0, "dining": 18.0}

# ── Variants of a room ───────────────────────────────────────────────
# A variant keeps its room type, so every house rule about that type still applies, but has
# its own sizes.
TWO_WHEELER = "two_wheeler"        # parking for motorcycles and scooters, when a car does not fit
LIVING_DINING = "living_dining"    # the living and the dining room as one
VARIANT_ROOM_TYPE: Dict[str, str] = {TWO_WHEELER: "parking", LIVING_DINING: "living"}
VARIANT_PROGRAM_SPECS: Dict[str, Dict[str, float]] = {
    TWO_WHEELER: {"min": 3.5, "preferred_min": 4.0, "preferred_max": 6.0, "max": 12.0, "min_width": 1.5, "max_aspect": 3.0},
    LIVING_DINING: {"min": 18.0, "preferred_min": 22.0, "preferred_max": 28.0, "max": 34.0, "min_width": 3.2, "max_aspect": 2.5},
}
# Rooms that open from the shared part of the house, never through a bedroom (or a toilet).
DOOR_PARTNERS: Dict[str, frozenset] = {
    "pooja": frozenset({"living", "dining", "passage", "corridor", "foyer"}),
    "utility": frozenset({"kitchen", "dining", "living", "passage", "corridor", "foyer"}),
}
# Clear size of a parking space between wall centre lines: (width along the road, depth).
# A car needs the first; two motorcycles side by side the second.
BAY_CLEAR_SIZE_M: Dict[str, Tuple[float, float]] = {"": (2.85, 5.15), TWO_WHEELER: (1.5, 2.3)}


def size_factor(room_type: str, spaciousness: Optional[str] = None) -> float:
    """Area multiplier for ``room_type`` under the requested room-size preference."""
    if room_type.lower() not in ENLARGEABLE_ROOM_TYPES:
        return 1.0
    return SPACIOUSNESS_FACTORS.get(spaciousness or "standard", 1.0)


# "auto" room sizes: go generous when even the bigger house (rooms at their preferred
# generous size, plus circulation and a car bay) covers at most this share of the land.
# "fill" is what "auto" means to the plot-filling planner: rooms may grow until the plot is used.
AUTO_GENEROUS_MAX_COVERAGE: float = 0.55
CIRCULATION_FACTOR: float = 1.2


def resolve_spaciousness(
    spaciousness: Optional[str], room_types: List[str], buildable_area_sqm: float, parking: bool = False,
) -> str:
    """The room-size preference to plan with: turns "auto" into "standard" or "generous"."""
    if spaciousness != "auto":
        return spaciousness or "standard"
    house = 0.0
    for rtype in room_types:
        spec = ROOM_PROGRAM_SPECS.get(rtype.lower())
        if spec:
            house += 0.5 * (spec["preferred_min"] + spec["preferred_max"]) * size_factor(rtype, "generous")
    house *= CIRCULATION_FACTOR
    if parking:
        house += PARKING_FIXED_WIDTH_M * PARKING_FIXED_LENGTH_M
    return "generous" if house <= AUTO_GENEROUS_MAX_COVERAGE * buildable_area_sqm else "standard"


def scaled_program_specs(spaciousness: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """``ROOM_PROGRAM_SPECS`` with the size ceiling raised for enlargeable rooms."""
    if not spaciousness or spaciousness == "standard":
        return ROOM_PROGRAM_SPECS
    out: Dict[str, Dict[str, float]] = {}
    for rtype, spec in ROOM_PROGRAM_SPECS.items():
        f = size_factor(rtype, spaciousness)
        out[rtype] = dict(spec) if f == 1.0 else {
            **spec,
            "max": spec["max"] * f,
            "preferred_max": spec["preferred_max"] * f,
        }
    return out


ROOM_AREA_CAPS_SQM: Dict[str, Tuple[float, float]] = {
    "toilet": (2.8, 6.0),
    "bathroom": (2.8, 6.0),
    "kitchen": (7.0, 12.0),
    "dining": (8.0, 14.0),
    "bedroom": (10.0, 15.0),
    "master_bedroom": (12.0, 18.0),
    "living": (14.0, 26.0),
    "parking": (15.0, 32.0),
    "utility": (3.0, 8.0),
    "store": (1.5, 8.0),
    "study": (8.0, 11.5),
    "foyer": (3.0, 8.0),
    "pooja": (2.0, 5.0),
    "verandah": (1.5, 25.0),
    "balcony": (3.0, 10.0),
    "staircase": (5.8, 12.0),
}

# ─────────────────────────────────────────────
# ROOM-TYPE DEFAULTS
# ─────────────────────────────────────────────

@dataclass
class RoomTypeDefaults:
    """Default constraints for a room type."""
    min_area_sqft: float = 80.0
    min_width_ft: float = 6.0
    min_length_ft: float = 8.0
    preferred_aspect_ratio: float = 2.0       # max preferred w:h
    max_aspect_ratio: float = 3.5
    requires_exterior_wall: bool = False
    requires_natural_light: bool = False
    requires_ventilation: bool = False
    default_door_width_m: float = 0.9
    default_window_width_m: float = 1.2
    window_sill_height_m: float = 0.9


ROOM_TYPE_DEFAULTS: Dict[str, RoomTypeDefaults] = {
    "living": RoomTypeDefaults(
        min_area_sqft=150, min_width_ft=10, min_length_ft=12,
        preferred_aspect_ratio=1.8, max_aspect_ratio=2.5,
        requires_exterior_wall=True, requires_natural_light=True,
        requires_ventilation=True,
        default_door_width_m=0.9, default_window_width_m=1.5,
    ),
    "dining": RoomTypeDefaults(
        min_area_sqft=100, min_width_ft=8, min_length_ft=10,
        preferred_aspect_ratio=1.8, max_aspect_ratio=2.5,
        requires_exterior_wall=True, requires_natural_light=True,
        requires_ventilation=True,
        default_door_width_m=0.9, default_window_width_m=1.2,
    ),
    "bedroom": RoomTypeDefaults(
        min_area_sqft=120, min_width_ft=10, min_length_ft=10,
        preferred_aspect_ratio=1.8, max_aspect_ratio=2.5,
        requires_exterior_wall=True, requires_natural_light=True,
        requires_ventilation=True,
        default_door_width_m=0.9, default_window_width_m=1.2,
    ),
    "master_bedroom": RoomTypeDefaults(
        min_area_sqft=180, min_width_ft=12, min_length_ft=12,
        preferred_aspect_ratio=1.8, max_aspect_ratio=2.5,
        requires_exterior_wall=True, requires_natural_light=True,
        requires_ventilation=True,
        default_door_width_m=1.0, default_window_width_m=1.5,
    ),
    "kitchen": RoomTypeDefaults(
        min_area_sqft=80, min_width_ft=7, min_length_ft=8,
        preferred_aspect_ratio=2.2, max_aspect_ratio=3.5,
        requires_exterior_wall=True, requires_natural_light=False,
        requires_ventilation=True,
        default_door_width_m=0.9, default_window_width_m=1.0,
    ),
    "toilet": RoomTypeDefaults(
        min_area_sqft=35, min_width_ft=4, min_length_ft=5,
        preferred_aspect_ratio=2.5, max_aspect_ratio=4.0,
        requires_exterior_wall=False, requires_natural_light=False,
        requires_ventilation=True,
        default_door_width_m=0.75, default_window_width_m=0.6,
        window_sill_height_m=1.5,
    ),
    "bathroom": RoomTypeDefaults(
        min_area_sqft=40, min_width_ft=5, min_length_ft=6,
        preferred_aspect_ratio=2.0, max_aspect_ratio=3.5,
        requires_exterior_wall=False, requires_natural_light=False,
        requires_ventilation=True,
        default_door_width_m=0.75, default_window_width_m=0.6,
        window_sill_height_m=1.5,
    ),
    "study": RoomTypeDefaults(
        min_area_sqft=80, min_width_ft=7, min_length_ft=8,
        preferred_aspect_ratio=2.0, max_aspect_ratio=3.0,
        requires_exterior_wall=True, requires_natural_light=True,
        requires_ventilation=True,
    ),
    "staircase": RoomTypeDefaults(
        min_area_sqft=63, min_width_ft=6.5, min_length_ft=9,
        preferred_aspect_ratio=2.0, max_aspect_ratio=3.5,
        requires_exterior_wall=False, requires_natural_light=False,
        requires_ventilation=False,
        default_door_width_m=0.9, default_window_width_m=0.9,
        window_sill_height_m=1.5,
    ),
    "store": RoomTypeDefaults(
        min_area_sqft=30, min_width_ft=4, min_length_ft=5,
        preferred_aspect_ratio=3.0, max_aspect_ratio=4.0,
        requires_exterior_wall=False, requires_natural_light=False,
        requires_ventilation=False,
        default_door_width_m=0.75, default_window_width_m=0.0,
    ),
    "utility": RoomTypeDefaults(
        min_area_sqft=30, min_width_ft=4, min_length_ft=5,
        preferred_aspect_ratio=3.0, max_aspect_ratio=4.0,
        requires_exterior_wall=False, requires_natural_light=False,
        requires_ventilation=False,
        default_door_width_m=0.75, default_window_width_m=0.0,
    ),
}

def get_room_defaults(room_type: str) -> RoomTypeDefaults:
    """Return defaults for a room type, falling back to generic defaults."""
    return ROOM_TYPE_DEFAULTS.get(room_type.lower(), RoomTypeDefaults())

# ─────────────────────────────────────────────
# PARKING DEFAULTS
# ─────────────────────────────────────────────

PARKING_MIN_WIDTH_M: float = 2.5
PARKING_MIN_LENGTH_M: float = 5.0
PARKING_DEFAULT_AREA_SQM: float = 15.0      # ~161 sqft
PARKING_CLEARANCE_M: float = 0.5
PARKING_FIXED_WIDTH_M: float = 3.0          # 2.5m clear + 0.5m clearance margin
PARKING_FIXED_LENGTH_M: float = 5.5         # 5.0m clear + 0.5m clearance margin
PARKING_FIXED_AREA_SQM: float = 16.5        # 3.0m x 5.5m = 16.5 sqm (~177 sqft)

# ─────────────────────────────────────────────
# DOOR DEFAULTS
# ─────────────────────────────────────────────

MAIN_ENTRANCE_WIDTH_M: float = 1.2
MAX_MAIN_ENTRANCE_WIDTH_M: float = 2.4     # a double-leaf door; wider requests are clamped
DEFAULT_DOOR_WIDTH_M: float = 0.9
TOILET_DOOR_WIDTH_M: float = 0.75
MAX_STAIR_OPENING_M: float = 1.5             # the staircase has an open, leafless entry as wide as the wall allows
PARKING_SHUTTER_WIDTH_M: float = 2.4
MIN_PARKING_SHUTTER_WIDTH_M: float = 2.1     # narrowest a car drives through; used in slightly narrower bays
DOOR_WALL_CLEARANCE_M: float = 0.30          # clearance: wall >= door_width + 0.30m
MIN_WALL_FOR_DOOR_M: float = 1.05            # minimum wall length to place any door (toilet 0.75 + 0.30)
MAX_CONVENIENCE_DOORS: int = 2               # at most 2 extra convenience doors beyond MST

# Priority 1: Editable door adjacency classification
# FORBIDDEN (cost = infinity, never place a door)
DOOR_ADJACENCY_FORBIDDEN: Set[Tuple[str, str]] = {
    ("toilet", "toilet"),
    ("toilet", "kitchen"),
    ("toilet", "dining"),
    ("bedroom", "bedroom"),
    ("bedroom", "kitchen"),
    ("parking", "toilet"),
    ("parking", "bedroom"),
    # Aliases
    ("bathroom", "bathroom"),
    ("toilet", "bathroom"),
    ("bathroom", "kitchen"),
    ("bathroom", "dining"),
    ("master_bedroom", "bedroom"),
    ("master_bedroom", "kitchen"),
    ("parking", "bathroom"),
    ("parking", "master_bedroom"),
    # The way to the roof is shared by the whole house: never through a private or wet room
    ("staircase", "bedroom"),
    ("staircase", "master_bedroom"),
    ("staircase", "toilet"),
    ("staircase", "bathroom"),
    ("staircase", "kitchen"),
    ("staircase", "parking"),
}

# PREFERRED (cost = 1)
DOOR_ADJACENCY_PREFERRED: Set[Tuple[str, str]] = {
    ("living", "dining"),
    ("living", "corridor"),
    ("dining", "kitchen"),
    ("bedroom", "toilet"),
    ("master_bedroom", "toilet"),
    ("bedroom", "bathroom"),
    ("master_bedroom", "bathroom"),
    ("corridor", "bedroom"),
    ("corridor", "master_bedroom"),
    ("corridor", "toilet"),
    ("corridor", "bathroom"),
    ("corridor", "living"),
    ("foyer", "living"),
    ("foyer", "corridor"),
    ("staircase", "corridor"),
}

# ACCEPTABLE (cost = 3)
DOOR_ADJACENCY_ACCEPTABLE: Set[Tuple[str, str]] = {
    ("living", "kitchen"),
    ("living", "bedroom"),          # only if no corridor exists in this candidate
    ("living", "master_bedroom"),   # only if no corridor exists in this candidate
    ("living", "toilet"),
    ("living", "bathroom"),
    ("dining", "corridor"),
    ("parking", "kitchen"),         # service access — allow at most ONE such door
    ("foyer", "dining"),
    ("foyer", "kitchen"),
    ("staircase", "living"),
    ("staircase", "foyer"),
}

# DISCOURAGED (cost = 8)
DOOR_ADJACENCY_DISCOURAGED: Set[Tuple[str, str]] = {
    ("dining", "bedroom"),
    ("dining", "master_bedroom"),
    ("parking", "living"),
    ("parking", "dining"),
    ("kitchen", "utility"),
    ("kitchen", "store"),
}

# ─────────────────────────────────────────────
# WINDOW DEFAULTS
# ─────────────────────────────────────────────

DEFAULT_WINDOW_WIDTH_M: float = 1.2
MIN_WINDOW_WIDTH_M: float = 0.6
VENTILATION_WINDOW_WIDTH_M: float = 0.6      # small vent for toilet/bathroom
DEFAULT_SILL_HEIGHT_M: float = 0.9
MIN_WALL_FOR_WINDOW_M: float = 1.0           # minimum wall length to place a window

# ─────────────────────────────────────────────
# ADJACENCY RULES
# ─────────────────────────────────────────────

@dataclass
class AdjacencyRule:
    """Adjacency preference for a room type."""
    preferred: List[str] = field(default_factory=list)
    avoid: List[str] = field(default_factory=list)


ADJACENCY_RULES: Dict[str, AdjacencyRule] = {
    "living": AdjacencyRule(preferred=["dining", "kitchen", "foyer"]),
    "dining": AdjacencyRule(preferred=["living", "kitchen"]),
    "kitchen": AdjacencyRule(preferred=["dining", "utility", "store"]),
    "bedroom": AdjacencyRule(preferred=["bathroom", "toilet", "living"], avoid=["kitchen"]),
    "master_bedroom": AdjacencyRule(preferred=["bathroom", "dressing"], avoid=["kitchen"]),
    "toilet": AdjacencyRule(preferred=["bedroom", "living"], avoid=["dining", "kitchen"]),
    "bathroom": AdjacencyRule(preferred=["bedroom", "master_bedroom"], avoid=["dining", "kitchen"]),
    "parking": AdjacencyRule(preferred=["foyer", "living"], avoid=["bedroom"]),
    "study": AdjacencyRule(preferred=["bedroom", "living"]),
}

# Zone-level adjacency preferences (fallback)
PREFERRED_ZONE_ADJACENCY: List[tuple] = [
    ("public", "service"),
    ("public", "private"),
    ("private", "service"),
]

@dataclass(frozen=True)
class AdjacencyRelation:
    """One architectural adjacency rule between two room types.

    kind:           "required" (basic planning logic), "preferred" (good practice)
                    or "avoid" (rooms that should not share a wall).
    weight:         importance inside the adjacency score.
    unless_present: the rule is skipped when a room of this type exists
                    (kitchen opens onto the living room only if there is no dining room).
    door:           a door is expected across the shared wall (positive rules only).
    """
    a: str
    b: str
    kind: str
    weight: float = 1.0
    unless_present: Optional[str] = None
    door: bool = True


# The single source of truth for room adjacency: used by the planner to rank
# plans and by the scorer to grade them.  "corridor" stands for a passage too.
ADJACENCY_RELATIONS: List[AdjacencyRelation] = [
    # ── required: the basic logic of a home ───────────────────────────
    AdjacencyRelation("kitchen", "dining", "required", 3.0),
    AdjacencyRelation("kitchen", "living", "required", 3.0, unless_present="dining"),
    AdjacencyRelation("living", "dining", "required", 3.0),
    AdjacencyRelation("master_bedroom", "toilet", "required", 3.0),
    AdjacencyRelation("bedroom", "toilet", "required", 2.0),
    # ── preferred: good practice ──────────────────────────────────────
    AdjacencyRelation("living", "kitchen", "preferred", 1.0),
    AdjacencyRelation("foyer", "living", "preferred", 1.5),
    AdjacencyRelation("kitchen", "utility", "preferred", 1.5),
    AdjacencyRelation("kitchen", "store", "preferred", 1.0),
    AdjacencyRelation("master_bedroom", "dressing", "preferred", 1.5),
    AdjacencyRelation("bedroom", "dressing", "preferred", 0.5),
    AdjacencyRelation("living", "pooja", "preferred", 1.0),
    AdjacencyRelation("living", "study", "preferred", 0.5),
    AdjacencyRelation("living", "verandah", "preferred", 0.5),
    AdjacencyRelation("parking", "living", "required", 2.0),
    AdjacencyRelation("living", "corridor", "preferred", 1.0),
    AdjacencyRelation("bedroom", "corridor", "preferred", 1.0),
    AdjacencyRelation("master_bedroom", "corridor", "preferred", 1.0),
    AdjacencyRelation("toilet", "corridor", "preferred", 1.0),
    AdjacencyRelation("bathroom", "corridor", "preferred", 1.0),
    AdjacencyRelation("staircase", "corridor", "preferred", 1.0),
    # ── avoid: noise, smell, privacy, hygiene ─────────────────────────
    AdjacencyRelation("kitchen", "toilet", "avoid", 2.0),
    AdjacencyRelation("kitchen", "bathroom", "avoid", 2.0),
    AdjacencyRelation("kitchen", "bedroom", "avoid", 1.5),
    AdjacencyRelation("kitchen", "master_bedroom", "avoid", 1.5),
    AdjacencyRelation("dining", "toilet", "avoid", 2.0),
    AdjacencyRelation("dining", "bathroom", "avoid", 2.0),
    AdjacencyRelation("pooja", "toilet", "avoid", 2.0),
    AdjacencyRelation("pooja", "bathroom", "avoid", 2.0),
    AdjacencyRelation("parking", "bedroom", "avoid", 1.5),
    AdjacencyRelation("parking", "master_bedroom", "avoid", 1.5),
    AdjacencyRelation("parking", "toilet", "avoid", 1.5),
]

# Canonical (required + preferred) adjacency pairs, in rule order
PREFERRED_ADJACENCY_PAIRS: List[Tuple[str, str]] = list(dict.fromkeys(
    (r.a, r.b) for r in ADJACENCY_RELATIONS if r.kind != "avoid"
))
AVOID_ADJACENCY_PAIRS: List[Tuple[str, str]] = [
    (r.a, r.b) for r in ADJACENCY_RELATIONS if r.kind == "avoid"
]

# ─────────────────────────────────────────────
# SCORING WEIGHTS
# ─────────────────────────────────────────────

SCORE_WEIGHTS: Dict[str, float] = {
    "adjacency": 0.20,
    "circulation": 0.20,
    "aspect_quality": 0.12,
    "buildable_utilization": 0.12,
    "natural_light": 0.10,
    "ventilation": 0.10,
    "dead_space_efficiency": 0.06,
    "parking_accessibility": 0.05,
    "building_coverage": 0.05,
    "constraint_compliance": 0.00,
}


# Dead space penalty weights
DEAD_SPACE_PENALTIES: Dict[str, float] = {
    "storage": 0.1,
    "passage": 0.05,
    "utility": 0.1,
    "unusable": 0.8,
}

# ─────────────────────────────────────────────
# CANDIDATE GENERATION & STRATEGY VARIATIONS
# ─────────────────────────────────────────────

DEFAULT_CANDIDATE_COUNT: int = 1
MAX_CANDIDATE_COUNT: int = 12
INTERNAL_CANDIDATE_COUNT: int = 29         # Generate more internally, return top N

STRATEGY_VARIATIONS: Dict[str, List[str]] = {
    # the main planner: divides the whole irregular plot into rooms
    "plot_bsp": [
        "fill_rows", "fill_rows_hub", "fill_cols", "fill_spine_hub",
        "fill_rows_mirror", "fill_rows_hub_mirror", "fill_cols_mirror", "fill_spine_hub_mirror",
        "fill_deep", "fill_deep_mirror",       # narrow plots only
    ],
    # backup: a rectangular house inside the plot
    "architect": [
        "rows_public_front", "cols_central_passage", "spine_hub",
        "rows_living_hub", "rows_public_front_mirror", "cols_central_passage_mirror",
        "spine_hub_mirror", "rows_living_hub_mirror",
        "strip_side_passage", "strip_side_passage_mirror",
    ],
    "public_private": ["left_private", "right_private", "reversed"],
    "service_core": ["left_core", "right_core", "central_core"],
    "side_corridor": ["left_corridor", "right_corridor"],
    "central_corridor": ["horizontal_corridor", "vertical_corridor"],
    "open_plan": ["standard", "alternate_axis", "service_first"],
    "compact": ["dense_front", "dense_corner"],
}

CANDIDATE_STRATEGIES: List[str] = list(STRATEGY_VARIATIONS.keys())

# Flattened list of (strategy, variation) pairs for generation pool
CANDIDATE_STRATEGY_VARIATION_PAIRS: List[tuple[str, str]] = [
    (strat, var)
    for strat, vars_list in STRATEGY_VARIATIONS.items()
    for var in vars_list
]

# Geometric deduplication tolerances
DEDUP_CENTROID_TOLERANCE_M: float = 0.35   # Euclidean distance in metres
DEDUP_AREA_TOLERANCE_SQM: float = 0.50     # Room area difference in sqm

# ─────────────────────────────────────────────
# DEFAULT FLOOR HEIGHT (for wall area calc)
# ─────────────────────────────────────────────

DEFAULT_FLOOR_HEIGHT_M: float = 3.0          # 10 feet
