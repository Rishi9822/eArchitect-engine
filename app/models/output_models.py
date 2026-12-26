"""
Pydantic output models for the eArchitect Geometry Engine API v1.

All geometry in metres.  Areas provided in both sqm and sqft.
"""
from __future__ import annotations

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field

from .common import Coordinate


# ─────────────────────────────────────────────
# LAYOUT METADATA
# ─────────────────────────────────────────────

class LayoutMetadata(BaseModel):
    """Top-level identifiers for a generated layout."""
    # room-size range the plan was made with ("auto" requests report what was chosen)
    spaciousness: str = "standard"
    id: str
    version: str = "1.0"
    engine_version: str
    engine_build: str = ""
    rules_version: str = "2.1.0"
    units: str = "metric"
    generation_time_ms: float = 0.0


# ─────────────────────────────────────────────
# PLOT & BUILDABLE AREA
# ─────────────────────────────────────────────

class PlotOutput(BaseModel):
    """Original plot boundary with area and orientation."""
    boundary: List[Coordinate]
    polygon: Optional[List[Coordinate]] = None
    points: Optional[List[Coordinate]] = None
    area_sqft: float
    area_sqm: float
    facing: str
    road_side: str


class BuildableAreaOutput(BaseModel):
    """Setback-applied buildable area."""
    boundary: List[Coordinate]
    polygon: Optional[List[Coordinate]] = None
    area_sqft: float
    area_sqm: float
    setback_m: float


# ─────────────────────────────────────────────
# ROOMS
# ─────────────────────────────────────────────

class RoomOutput(BaseModel):
    """A generated room with geometry and metadata."""
    id: str
    type: str
    variant: Optional[str] = None      # "two_wheeler" parking or a "living_dining" room
    area_sqft: float
    area_sqm: float
    polygon: List[Coordinate]
    boundary: Optional[List[Coordinate]] = None
    centroid: Coordinate
    aspect_ratio: float
    zone: Literal["public", "private", "service", "parking", "dead"]
    min_width_m: float = 0.0
    min_length_m: float = 0.0
    has_exterior_wall: bool = False
    has_window: bool = False
    has_ventilation: bool = True
    mechanical_ventilation: bool = False
    ventilation_shaft: bool = False
    carpet_area_sqm: float = 0.0
    carpet_area_sqft: float = 0.0
    carpet_polygon: Optional[List[Coordinate]] = None
    built_up_area_sqm: float = 0.0
    built_up_area_sqft: float = 0.0
    super_built_up_area_sqm: float = 0.0
    super_built_up_area_sqft: float = 0.0
    wall_footprint_area_sqm: float = 0.0
    is_orthogonal: bool = True
    min_internal_angle_deg: float = 90.0
    inscribed_circle_diameter_m: float = 0.0


# ─────────────────────────────────────────────
# WALLS
# ─────────────────────────────────────────────

class WallSegment(BaseModel):
    """A classified wall segment with room relationships."""
    id: str
    start: Coordinate
    end: Coordinate
    type: Literal["exterior", "interior"]
    thickness: float = Field(description="Wall thickness in metres")
    length: float
    orientation: str = ""          # "horizontal", "vertical", "diagonal"
    bearing_deg: float = 0.0       # degrees from north (0-360)
    room_a: Optional[str] = None   # Room ID on one side
    room_b: Optional[str] = None   # Room ID on other side (null for exterior)


class WallOutline(BaseModel):
    """Walls as drawn: joined at the corners, with doors, windows and entrance cut out."""
    type: Literal["exterior", "interior"]
    boundary: List[Coordinate]
    holes: List[List[Coordinate]] = Field(default_factory=list)


# ─────────────────────────────────────────────
# FURNITURE
# ─────────────────────────────────────────────

class FurnitureItem(BaseModel):
    """A piece of furniture, a car or the stair, at its real size.

    ``polygon`` starts with the two corners at its back (against the wall; for the
    stair the edge you step onto) and goes on with the two at its front.
    """
    id: str
    room_id: str
    type: str
    polygon: List[Coordinate]
    width_m: float
    depth_m: float
    details: Dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────
# DOORS
# ─────────────────────────────────────────────

class DoorOutput(BaseModel):
    """An internal or entrance door, a door onto a terrace, or an opening without a leaf (staircase)."""
    id: str
    type: Literal["main_entrance", "internal", "service", "shutter", "opening", "terrace"]
    width: float
    position: Coordinate
    wall_id: Optional[str] = None
    from_room: Optional[str] = None
    to_room: Optional[str] = None


# ─────────────────────────────────────────────
# WINDOWS
# ─────────────────────────────────────────────

class WindowOutput(BaseModel):
    """A window placed on an exterior wall."""
    id: str
    room_id: str
    wall_id: Optional[str] = None
    position: Coordinate
    width: float
    height_m: float = 1.2
    area_sqm: float = 0.0
    type: Literal["standard", "ventilation", "picture"]
    sill_height_m: float = 0.9
    orientation: str = ""


# ─────────────────────────────────────────────
# ENTRANCES
# ─────────────────────────────────────────────

class EntranceOutput(BaseModel):
    """Main entrance entity."""
    id: str
    type: str = "main"
    side: str
    position: Coordinate
    width: float
    wall_id: Optional[str] = None
    room_id: Optional[str] = None
    from_room: Optional[str] = None    # the parking space one enters from, when the door is in its wall
    direction: str = ""


# ─────────────────────────────────────────────
# PARKING
# ─────────────────────────────────────────────

class ParkingOutput(BaseModel):
    """Parking entity with dimensional constraints."""
    id: str
    room_id: str
    polygon: List[Coordinate]
    vehicle_type: str = "car"
    width_m: float
    length_m: float
    area_sqft: float
    area_sqm: float
    road_access: bool = False
    meets_minimum: bool = True


# ─────────────────────────────────────────────
# CORRIDORS
# ─────────────────────────────────────────────

class CorridorOutput(BaseModel):
    """A first-class corridor/circulation element."""
    id: str
    type: str = "corridor"
    polygon: List[Coordinate]
    centroid: Optional[Coordinate] = None
    area_sqm: float = 0.0
    area_sqft: float = 0.0
    width: float = 0.0
    length: float = 0.0
    connected_rooms: List[str] = Field(default_factory=list)
    entrance_connection: bool = False


# ─────────────────────────────────────────────
# DEAD SPACES
# ─────────────────────────────────────────────

class DeadSpaceOutput(BaseModel):
    """Leftover polygon classified by potential use."""
    id: str
    polygon: List[Coordinate]
    area_sqft: float
    area_sqm: float
    classification: Literal["storage", "passage", "utility", "unusable"]


# ─────────────────────────────────────────────
# CIRCULATION
# ─────────────────────────────────────────────

class CirculationBreakdown(BaseModel):
    """Sub-scores contributing to circulation quality."""
    privacy_depth: float = 1.0
    public_private_separation: float = 1.0
    path_efficiency: float = 1.0
    service_isolation: float = 1.0
    corridor_presence: float = 1.0
    toilet_access: float = 1.0
    bedroom_no_toilet_access: bool = False


class CirculationOutput(BaseModel):
    """Room connectivity analysis."""
    connected: bool = False
    reachable_rooms: int = 0
    total_rooms: int = 0
    dead_ends: int = 0
    graph_edges: int = 0
    score: float = 0.0
    breakdown: Optional[Dict[str, float]] = None
    circulation_breakdown: Optional[Dict[str, float]] = None



# ─────────────────────────────────────────────
# MEASUREMENTS
# ─────────────────────────────────────────────

class MeasurementsOutput(BaseModel):
    """
    Estimator-ready geometric measurements.

    The Platform's estimator module will consume these values.
    NO material prices or cost calculations here.
    """
    plot_area_sqm: float = 0.0
    plot_area_sqft: float = 0.0
    buildable_area_sqm: float = 0.0
    buildable_area_sqft: float = 0.0
    site_buildable_area_sqm: float = 0.0   # setback-reduced plot; buildable_area_* is the envelope actually built on
    open_land_area_sqm: float = 0.0        # site_buildable - envelope (yard / garden)
    coverage_ok: bool = True               # ground coverage within the permitted maximum
    building_coverage: float = 0.0         # built-up area / plot area
    room_area_sqm: float = 0.0
    room_area_sqft: float = 0.0
    built_up_area_sqm: float = 0.0
    built_up_area_sqft: float = 0.0
    exterior_wall_length_m: float = 0.0
    interior_wall_length_m: float = 0.0
    total_wall_length_m: float = 0.0
    exterior_wall_area_sqm: float = 0.0
    interior_wall_area_sqm: float = 0.0
    floor_area_sqm: float = 0.0
    floor_area_sqft: float = 0.0
    roof_area_sqm: float = 0.0
    roof_area_sqft: float = 0.0
    total_door_count: int = 0
    total_window_count: int = 0
    perimeter_m: float = 0.0
    corridor_area_sqm: float = 0.0
    corridor_area_sqft: float = 0.0
    carpet_area_sqm: float = 0.0
    carpet_area_sqft: float = 0.0
    super_built_up_area_sqm: float = 0.0
    super_built_up_area_sqft: float = 0.0
    total_wall_footprint_area_sqm: float = 0.0
    total_wall_footprint_area_sqft: float = 0.0
    independent_wall_footprint_sqm: float = 0.0
    masonry_wall_volume_m3: float = 0.0
    masonry_wall_volume_cuft: float = 0.0


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

class MetricsOutput(BaseModel):
    """Distinct architectural metrics — not to be confused with scores."""
    building_coverage: float = 0.0               # built-up / plot area
    building_coverage_percentage: float = 0.0
    buildable_utilization: float = 0.0            # room area / buildable area
    buildable_utilization_percentage: float = 0.0
    dead_space_area_sqm: float = 0.0
    dead_space_area_sqft: float = 0.0
    dead_space_percentage: float = 0.0


# ─────────────────────────────────────────────
# SCORE
# ─────────────────────────────────────────────

class ScoreBreakdown(BaseModel):
    """Detailed quality score breakdown."""
    buildable_utilization: float = 0.0
    program_fit: float = 0.0
    building_coverage: float = 0.0
    aspect_quality: float = 0.0
    adjacency: float = 0.0
    adjacency_breakdown: Optional[List[Dict[str, Any]]] = None
    circulation: float = 0.0
    natural_light: float = 0.0
    ventilation: float = 0.0
    parking_accessibility: float = 0.0
    dead_space_efficiency: float = 0.0
    constraint_compliance: float = 0.0
    overall: float = 0.0
    components: Optional[Dict[str, float]] = None   # weighted component scores, keyed like ``weights``
    weights: Optional[Dict[str, float]] = None
    score_weights_used: Optional[Dict[str, float]] = None



# ─────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────

class ValidationItem(BaseModel):
    """A single validation warning or error."""
    code: str
    severity: Literal["warning", "error"]
    message: str
    details: Optional[Dict[str, Any]] = None


class ValidationOutput(BaseModel):
    """Validation summary for a layout candidate."""
    valid: bool = True
    warnings: List[ValidationItem] = Field(default_factory=list)
    errors: List[ValidationItem] = Field(default_factory=list)
    constraints_checked: List[str] = Field(default_factory=list)


# ─────────────────────────────────────────────
# CANDIDATE
# ─────────────────────────────────────────────

class MovableWall(BaseModel):
    """A wall the user may drag: ``distance`` in metres along ``normal``, from ``min`` to ``max``."""
    start: Coordinate
    end: Coordinate
    normal: Coordinate
    min: float
    max: float
    rooms: List[str]


class VastuRuleOutput(BaseModel):
    """How well one room (or the entrance) stands by Vastu."""
    room_id: str
    type: str
    zone: Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW", "C"]
    rating: Literal["ideal", "acceptable", "avoid"]
    ideal: List[str]
    weight: float


class VastuOutput(BaseModel):
    score: float
    rules: List[VastuRuleOutput]


class OpenSpaceOutput(BaseModel):
    """Open land inside the buildable area, by where it lies as seen from the road."""
    area_sqm: float
    main: Literal["front", "back", "side", "court", "around", "none"]
    front_sqm: float
    back_sqm: float
    side_sqm: float
    court_sqm: float                       # shut off from the road by the house


class DesignOutput(BaseModel):
    """What sets an option apart, taken from the finished plan (ground floor only)."""
    concept: Optional[Literal["front", "court", "side", "back", "wing"]] = None   # set when the plan was made for one
    open_space: OpenSpaceOutput
    bedrooms: Optional[Literal["wing", "split", "behind", "front", "mixed"]] = None   # in relation to the living room


class CandidateLayout(BaseModel):
    """A single candidate layout with all data."""
    id: str
    strategy: str
    variation: Optional[str] = None
    is_fallback: bool = False
    # room-size range this plan was made with, and side spaces the planner added by itself
    spaciousness: str = "standard"
    added_rooms: List[str] = Field(default_factory=list)
    design: Optional[DesignOutput] = None
    footprint: Optional[Dict[str, Any]] = None
    rooms: List[RoomOutput]
    walls: List[WallSegment]
    wall_outlines: List[WallOutline] = Field(default_factory=list)
    furniture: List[FurnitureItem] = Field(default_factory=list)
    movable_walls: List[MovableWall] = Field(default_factory=list)
    doors: List[DoorOutput]
    windows: List[WindowOutput]
    entrances: List[EntranceOutput]
    parking: List[ParkingOutput]
    dead_spaces: List[DeadSpaceOutput]
    circulation: CirculationOutput
    circulation_breakdown: Optional[Dict[str, float]] = None
    measurements: MeasurementsOutput
    metrics: MetricsOutput
    score: ScoreBreakdown
    vastu: Optional[VastuOutput] = None        # only when ``preferences.vastu`` is set
    validation: ValidationOutput
    audit: List[Dict[str, Any]] = Field(default_factory=list)
    corridors: List[CorridorOutput] = Field(default_factory=list)
    timings: Optional[Dict[str, float]] = None
    # Populated only for rejected candidates — the first hard-gate error code
    # that caused rejection, or BELOW_DIVERSITY_THRESHOLD for valid-but-pruned.
    rejection_reason: Optional[str] = None


# ─────────────────────────────────────────────
# TOP-LEVEL RESPONSE
# ─────────────────────────────────────────────

class LayoutResponse(BaseModel):
    """
    Top-level API response for POST /api/v1/layouts/generate.

    Contains the plot/buildable boundaries, all candidates,
    and a pointer to the best one.
    """
    layout: LayoutMetadata
    plot: PlotOutput
    buildable_area: BuildableAreaOutput
    candidates: List[CandidateLayout]
    best_candidate_id: str

    # Timing breakdown (milliseconds)
    timing: Optional[Dict[str, float]] = None
    rejected_candidates: List[CandidateLayout] = Field(default_factory=list)


# ─────────────────────────────────────────────
# ERROR RESPONSE
# ─────────────────────────────────────────────

class EngineErrorResponse(BaseModel):
    """Structured error response."""
    error_code: str
    message: str
    details: Optional[Dict[str, Any]] = None
