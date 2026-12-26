# eArchitect Geometry Engine

A standalone computational geometry and architectural layout engine for automated floor-plan generation.

The Engine is the mathematical foundation for the larger **eArchitect SaaS platform**. It accepts plot boundaries, room requirements, entrance preferences, and zoning rules, and produces validated CAD-ready architectural floor plans, wall graphs, window/door placements, circulation connectivity models, quality scores, and estimator-ready geometric measurements.

> **Architectural Boundary**: This repository contains **only** the geometry and layout engine. It does **not** contain UI, frontend frameworks, database connections, authentication, material pricing databases, or estimator cost calculation logic.

---

## Features

- **Plot Geometry Validation**: Comprehensive checks for minimum vertices, self-intersections, non-finite coords, zero-length edges, and orientation.
- **Setback Handling**: Inward buffer calculation with flat/mitre joins and collapse protection.
- **Plot BSP Planner (main planner)**: Divides the whole buildable polygon into rooms, so the house takes the shape of the irregular plot. Most rooms are rectangular, edge rooms follow the plot's slanted walls, and odd corners become a store, utility or verandah.
- **Search for uneven plots and long wish lists** (`strategies/plot_search.py`, runs first): the same straight cuts through the whole plot, but improved step by step (simulated annealing with a fixed seed and a counted effort) until every house rule is kept. Land the rooms cannot use becomes garden at the awkward spots of the plot. If not everything fits, extra rooms are left out first, then the staircase, and the car bay last; each is reported.
- **Arriving through the parking**: the car bay lies on the road and may be irregular in shape (up to 32 m2), as long as a car has a straight way in of 2.85 x 5.15 m. Where it shares a wall with the living room or foyer, **the front door is in that wall** (`entrances[].from_room`): road, parking, living room. Otherwise the door is on the road side beside the bay.
- **Never silently without parking**: where a car does not fit with the rest of the request, living and dining become one room (`preferences.living_dining`: `auto` | `combined` | `separate`) or a space for motorcycles of at least 1.5 x 2.3 m is planned (room `variant: "two_wheeler"`), with the warning `LIVING_DINING_COMBINED` or `TWO_WHEELER_PARKING`.
- **Room sizes of a home**: a study stays under 11.5 m2 and never grows with the plot; living, dining and kitchen are kept to about 30, 18 and 15 m2 when there is a choice (a preference, not a limit), unless more is asked for. A pooja room or utility is never entered through a bedroom or toilet.
- **Staircase to the roof**: Planned by default, also for a ground-floor-only house (`preferences.staircase`).
- **Two floors**: list the first floor's rooms in `upper_rooms`. The first floor stands on the whole footprint of the ground floor (the car bay and verandah are built over), is reached by the same staircase from the same side, and has no entrance of its own. Where it is smaller than the ground floor, the rest is a terrace with a door to it.
- **Furniture**: Beds, wardrobes, kitchen counter, sanitary ware, dining table, car and stair flights are placed to scale, clear of door swings, which proves that they fit; the audit checks them independently.
- **Editing**: Move walls, swap rooms, or lock rooms and plan the rest again (`POST /api/v1/layouts/edit`).
- **Vastu**: Optional preference (`preferences.vastu`) with a report per room. It chooses between sound plans and never overrides a building rule.
- **Options to choose between** (`candidate_count` 2 or more): the first candidate is the recommended plan. The others are **design concepts** planned by the same plot search with the same rooms and one more requirement (`app/layout/strategies/concepts.py`): a front garden, a sheltered garden in a bend of the house, a side garden, a back garden, or the bedrooms in their own wing. Plans that differ by no more than swapped rooms or a mirrored house are not offered twice (`app/layout/design_options.py`), so fewer options than asked for may come back. A rectangular house is used only when no plot-shaped plan exists.
- **What an option is chosen by**: every ground-floor candidate has `design`: `concept` (set only when the finished plan shows it), `open_space` (`main` and the open land in the `front`, `back`, `side` and `court` position, as seen from the road, inside the buildable area) and `bedrooms` (`behind`, `front`, `wing`, `split` or `mixed`, in relation to the living room).
- **Architect Planner (footprint-first, the backup)**: Works like a draftsperson on irregular plots. It rotates the plot into a street-aligned frame, plans one or two orthogonal blocks of rooms (public front block, private rear block with a passage; or public and private columns around a central passage; or a single column along a side passage for narrow plots), and fits the blocks inside the polygon. Rooms tile the footprint exactly, so there are no slivers, dead corners or oddly shaped rooms; leftover plot land is reported as open yard (`open_land_area_sqm`).
- **Independent Architectural Audit**: Every candidate is checked by `app/layout_audit.py` (polygon hygiene, closed envelope, openings, toilet access, circulation, room sizes, light and ventilation, entrance, area accounting, orthogonality). Invalid candidates are never returned as results; a request with no valid layout gets `422 LAYOUT_INFEASIBLE`.
- **Graceful Degradation**: If the full programme cannot fit, the engine retries as a 1BHK (then without a separate dining room) and says so in a `PROGRAM_DEGRADED` warning; parking that cannot be fitted is reported as `OPTIONAL_ROOM_OMITTED`.
- **Legacy BSP strategies**: the older recursive-BSP families remain only as a fallback when the architect planner cannot plan a plot.
- **Room Completeness & Overlap Validation**: Guarantees all requested rooms exist and do not overlap.
- **Enhanced Wall Extraction**: Wall classification (exterior vs. interior), collinear segment merging (eliminates tiny artifacts), wall IDs, and room-to-wall adjacency mapping.
- **Architectural Openings**: Main entrance placement on exterior walls, internal room-to-room doors, and natural light/ventilation window generation.
- **Dedicated Parking Entity**: Specialized dimensional validation (min width/length) and road accessibility analysis.
- **Circulation Analysis**: Graph-based room reachability, BFS connectivity checks, and dead-end penalties.
- **10-Factor Architectural Scoring**:
  - Buildable Utilization
  - Building Coverage
  - Room-Type Aspect Quality
  - Room-Level Adjacency
  - Circulation Efficiency
  - Natural Light Availability
  - Ventilation Exposure
  - Parking Accessibility
  - Dead Space Efficiency
  - Constraint Compliance
- **Estimator-Ready Geometric Measurements**: Dual units (metric `_sqm`/`_m` and imperial `_sqft`/`_ft`) for plot, buildable, room, wall, floor, and roof areas with door/window counts.
- **Multi-Candidate Generation & Ranking**: Plans several variations (`rows_public_front`, `rows_living_hub`, `cols_central_passage`, `strip_side_passage`, plus mirrored forms) and returns the best distinct, valid topologies. The planner is deterministic.
- **Structured Error Codes**: Clear machine-readable error responses (`INVALID_PLOT`, `NO_BUILDABLE_AREA`, `LAYOUT_INFEASIBLE`, etc.).

---

## Architecture

```
app/
├── main.py                          # FastAPI application factory & startup
├── config.py                        # Centralized constants, defaults & env vars
│
├── api/
│   ├── routes.py                    # Versioned API routes (/api/v1) & compat alias
│   └── errors.py                    # Typed exceptions and JSON error handlers
│
├── models/
│   ├── common.py                    # Coordinate, Point
│   ├── input_models.py              # GenerateLayoutRequest, RoomRequirement, etc.
│   └── output_models.py             # LayoutResponse, CandidateLayout, Measurements, etc.
│
├── geometry/
│   ├── validation.py                # Plot polygon validation
│   ├── normalization.py             # Coordinate snapping & CCW orientation
│   ├── setback.py                   # Inward buffer setback processing
│   ├── polygon_utils.py             # Geometric helpers, splitting, aspect ratios
│   └── measurements.py             # Geometric measurements for estimator
│
├── layout/
│   ├── frame.py                     # Road-aligned (u, v) frame for irregular plots
│   ├── strategies/plot_search.py    # Main planner: improves plans until all rules are kept
│   ├── strategies/plot_bsp.py       # Plot-shaped planning: cuts, room sizes, fixed arrangements
│   ├── ground.py                    # How much two plans differ
│   ├── alternatives.py              # More options: the same rooms arranged differently
│   ├── strategies/architect.py      # Footprint-first architect planner (backup)
│   ├── strategies/*.py              # Legacy BSP strategies (fallback only)
│   ├── bsp.py                       # Constraint-aware BSP (room specs, legacy generator)
│   ├── room_assignment.py           # Assignment validation & overlap detection
│   ├── constraints.py               # Pre-feasibility checks & hard/soft constraints
│   ├── entrance.py                  # Exterior entrance placement
│   ├── doors.py                     # Internal door generation on shared walls
│   ├── windows.py                   # Window generation on exterior walls
│   ├── parking.py                   # Parking dimensional validation
│   └── circulation.py               # Graph-based circulation model
│
├── walls/
│   └── extractor.py                 # Wall classification, collinear merging, IDs
│
├── scoring/
│   ├── scorer.py                    # 10-factor weighted scoring
│   ├── adjacency.py                 # Room-level adjacency rules & evaluation
│   └── metrics.py                   # Natural light, ventilation, dead-space scoring
│
├── optimization/
│   ├── candidates.py                # Multi-strategy candidate generation
│   └── ranking.py                   # Candidate ranking & selection
│
├── layout_audit.py                  # Independent architectural audit of every candidate
│
└── services/
    └── layout_service.py            # End-to-end orchestration pipeline
```

---

## API Endpoints

### 1. Health & Version

- `GET /api/v1/health` — Service health check
- `GET /api/v1/version` — Engine version and API metadata
- `GET /health` — Legacy root health check

### 2. Generate Layout

- `POST /api/v1/layouts/generate` — Primary layout generation endpoint
- `POST /generate-layout` — Backward-compatible alias

### 3. Edit a Layout

- `POST /api/v1/layouts/edit` — change a plan the engine made before

The engine keeps nothing between requests. Send `plot`, `rooms`, `entrance` and `preferences` exactly as in the generate request, the
rooms of the candidate as `plan` (`{"rooms": [{"id", "type", "variant", "polygon"}], "spaciousness", "added_rooms"}`; `variant` only where the candidate has one), and one `operation`:

| `kind` | Fields | Result |
|---|---|---|
| `move_wall` | `start`, `end`, `distance` | The wall of the candidate's `movable_walls` moved along its `normal` (metres, between `min` and `max`) |
| `swap_rooms` | `room_a`, `room_b` | The two rooms change places |
| `replan` | `locked`, `attempt` | Up to 3 other arrangements of the unlocked rooms. Locked rooms and the car bay stay. First the rooms are reshuffled inside the parts of the house as they are; then the land around the locked rooms is divided afresh, so the passage may move |
| `check` | | The same plan, completed and audited (to reopen a saved plan) |

For a house of two floors also send `upper_rooms` as generated and `plan.upper` (`{"rooms": [...], "added_rooms": [...]}`, the rooms of
`upper_floors[0]`). `move_wall`, `swap_rooms` and `replan` take `floor: 0` (ground, the default) or `1`. The staircase cannot be moved, and
the first floor may not reach past the ground floor.

The response has the shape of a generate response. After `move_wall` and `swap_rooms` read `validation`: a plan that now breaks a rule is
returned with its errors, so that the user can see why. `replan` only returns valid plans.

#### Request Schema Example (generate)

```json
{
  "plot": {
    "points": [
      {"x": 0, "y": 0},
      {"x": 18, "y": 0},
      {"x": 20, "y": 8},
      {"x": 10, "y": 16},
      {"x": 0, "y": 12}
    ],
    "facing": "north",
    "road_side": "front",
    "setback": 2.0
  },
  "rooms": [
    {"type": "living", "count": 1, "min_area": 150, "priority": 10},
    {"type": "dining", "count": 1, "min_area": 100, "priority": 15},
    {"type": "kitchen", "count": 1, "min_area": 80, "priority": 20},
    {"type": "bedroom", "count": 2, "min_area": 120, "priority": 30},
    {"type": "toilet", "count": 1, "min_area": 40, "priority": 40}
  ],
  "entrance": {
    "side": "front",
    "width": 1.2
  },
  "preferences": {
    "parking": true,
    "ventilation_priority": true,
    "natural_light_priority": true,
    "staircase": true,
    "vastu": false,
    "living_dining": "auto"
  },
  "candidate_count": 3,
  "seed": 42
}
```

#### Two floors

Add the first floor's rooms as `upper_rooms` (same shape as `rooms`; no parking and no staircase, which the engine adds). Bedrooms upstairs
need a toilet upstairs. `rooms` and `upper_rooms` together stay within the room limit below.

Each candidate then has `level: 0` and `upper_floors`, a list with the first floor: `level: 1`, `arrival` (the staircase's room id),
`terraces` (`[{"polygon", "area_sqm"}]`) and its own `rooms`, `walls`, `doors`, `windows`, `furniture`, `score`, `validation` and
`movable_walls`. A door to a terrace has type `terrace` and `to_room: null`. Only ground floors that can carry a first floor are returned;
if none can, the answer is `422 LAYOUT_INFEASIBLE`. Requests without `upper_rooms` are answered exactly as before. Expect two floors to take
two to three times as long as one.

#### Response Structure Summary

```json
{
  "layout": {
    "id": "layout_...",
    "version": "1.0",
    "engine_version": "2.1.0",
    "units": "metric",
    "generation_time_ms": 42.5
  },
  "plot": {
    "boundary": [...],
    "area_sqft": 2228.2,
    "area_sqm": 207.0,
    "facing": "north",
    "road_side": "front"
  },
  "buildable_area": {
    "boundary": [...],
    "area_sqft": 1184.26,
    "area_sqm": 110.02,
    "setback_m": 2.0
  },
  "candidates": [
    {
      "id": "layout_..._c0",
      "strategy": "architect",
      "variation": "rows_public_front",
      "rooms": [...],
      "walls": [...],
      "doors": [...],
      "windows": [...],
      "entrances": [...],
      "parking": [...],
      "dead_spaces": [...],
      "circulation": {...},
      "measurements": {
        "plot_area_sqm": 207.0,
        "plot_area_sqft": 2228.2,
        "buildable_area_sqm": 110.02,
        "buildable_area_sqft": 1184.26,
        "room_area_sqm": 110.02,
        "room_area_sqft": 1184.26,
        "built_up_area_sqm": 110.02,
        "built_up_area_sqft": 1184.26,
        "exterior_wall_length_m": 42.5,
        "interior_wall_length_m": 28.1,
        "total_wall_length_m": 70.6,
        "exterior_wall_area_sqm": 127.5,
        "interior_wall_area_sqm": 84.3,
        "floor_area_sqm": 110.02,
        "floor_area_sqft": 1184.26,
        "roof_area_sqm": 110.02,
        "roof_area_sqft": 1184.26,
        "total_door_count": 6,
        "total_window_count": 5,
        "perimeter_m": 42.5
      },
      "metrics": {
        "building_coverage": 0.5315,
        "building_coverage_percentage": 53.15,
        "buildable_utilization": 1.0,
        "buildable_utilization_percentage": 100.0,
        "dead_space_area_sqm": 0.0,
        "dead_space_area_sqft": 0.0,
        "dead_space_percentage": 0.0
      },
      "score": {
        "buildable_utilization": 1.0,
        "building_coverage": 1.0,
        "aspect_quality": 0.92,
        "adjacency": 0.95,
        "circulation": 0.88,
        "natural_light": 1.0,
        "ventilation": 1.0,
        "parking_accessibility": 1.0,
        "dead_space_efficiency": 1.0,
        "constraint_compliance": 1.0,
        "overall": 0.958
      },
      "validation": {
        "valid": true,
        "warnings": [],
        "errors": [],
        "constraints_checked": [...]
      }
    }
  ],
  "best_candidate_id": "layout_..._c0",
  "timing": {...}
}
```

---

## Units & Conventions

- **Internal Geometry**: Metres ($m$, $m^2$).
- **API Inputs**: Room minimum areas are accepted in square feet (`sq_ft`).
- **Conversion Factor**: $1 \text{ sq ft} = 0.092903 \text{ sq m}$.
- **API Outputs**: Areas are explicitly tagged with `_sqm` or `_sqft`, lengths with `_m` or `_ft`.
- **Coordinate System**: Cartesian 2D coordinates $(x, y)$ in metres.

---

## Structured Error Codes

When a request cannot be processed or a layout is impossible, the Engine returns a `422 Unprocessable Entity` with a structured payload:

```json
{
  "error_code": "LAYOUT_INFEASIBLE",
  "message": "Total required area (1500 sqft) exceeds available buildable area (400 sqft).",
  "details": {
    "required_area_sqft": 1500,
    "available_area_sqft": 400,
    "required_rooms": 5
  }
}
```

Common error codes:
- `INVALID_PLOT`: Plot polygon has fewer than 3 vertices, is self-intersecting, or has zero area.
- `INVALID_SETBACK`: Setback value is negative or invalid.
- `NO_BUILDABLE_AREA`: Setback completely eliminates the plot area.
- `ROOM_REQUIREMENT_INVALID`: Room requirement specification is invalid.
- `LAYOUT_INFEASIBLE`: Requested room areas cannot physically fit inside the buildable polygon.
- `EDIT_INVALID`: The change is impossible (no such wall, a room would be cut in pieces, rooms overlap ...); the message is written for the user.
- `EDIT_NO_ALTERNATIVE`: No other good arrangement exists with these rooms locked.
- `INVALID_REQUEST`: The body failed validation (see "Request limits").
- `REQUEST_TIMEOUT` (504): Generation exceeded `ENGINE_REQUEST_TIMEOUT_S`.
- `GEOMETRY_INVALID`: Internal geometric computation failure.
- `INTERNAL_ERROR` (500): Unexpected failure; the response carries only an `error_id` that matches the server log.

`LAYOUT_INFEASIBLE` is also returned when the plot is feasible on paper but no candidate passes the architectural audit; `details.failure_codes` lists the most frequent audit failures. Add `?debug=full` to receive the rejected candidates instead (diagnostics only).

---

## Request limits

Requests are bounded to protect the engine: at most 200 plot vertices, coordinates within ±10,000 m, setback ≤ 100 m, at most 30 room entries and 40 rooms in total (`count` ≤ 20), room `type` ≤ 40 characters (letters, digits, `_`, `-`, space), room areas ≤ 100,000 sq ft, entrance width ≤ 10 m (wider than 2.4 m is clamped with an `ENTRANCE_WIDTH_CLAMPED` warning), `candidate_count` ≤ 10. Non-finite numbers are rejected.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `ENGINE_ALLOWED_ORIGINS` | local dev origins | Comma-separated CORS origins. Credentials are never allowed. |
| `ENGINE_LOG_LEVEL` | `INFO` | Logging level |
| `ENGINE_REQUEST_TIMEOUT_S` | `90` | Wall-clock limit per generate request (504 beyond it) |
| `ENGINE_MAX_CONCURRENT` | `4` | Layouts computed at the same time |
| `ENGINE_CONCEPT_WORKERS` | cores − 1, at most `3` (`0` on 1–2 cores) | Processes that search for the other design options side by side, about 100 MB each; started with the server. `0` or `1`: one search after the other (same plans, slower) |
| `ENGINE_VERSION` / `ENGINE_BUILD` | `2.1.0` / git sha + time | Reported in responses |

---

## Local Development & Testing

### 1. Install Dependencies
```bash
pip install -r requirements-dev.txt   # runtime + test tooling (requirements.txt = runtime only)
```

### 2. Run Tests
```bash
pytest tests/ -v
```
Layout quality is measured by two benchmarks; run them before and after any change to a planner:
```bash
python -m benchmarks.layout_benchmark --out after.json --compare before.json                  # 36 tidy cases
python -m benchmarks.irregular_benchmark --workers 4 --out after.json --compare before.json   # 92 uneven plots, all road sides, extra rooms
```

### 3. Start Development Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## Docker & Docker Compose

### Run with Docker Compose
```bash
docker compose up -d --build
```
The Engine will be available at `http://localhost:8001` (bound to loopback; the container runs as a non-root user with a health check).

### Build & Run Container Directly
```bash
docker build -t earchitect-engine .
docker run -p 8000:8000 earchitect-engine
```

---

## Estimator Boundary

The Geometry Engine is strictly decoupled from the Estimator module:

```
eArchitect Geometry Engine
        │
        │ Output: Geometry + Geometric Measurements
        ▼
eArchitect Platform
        │
        ▼
Estimator Module (Materials, Pricing, Labor, Rates, Regional Factors)
```

## Larger programmes and room sizes

- **Spine layout** (`spine_hub`, `spine_hub_mirror`): public rooms in a front row, then a central hall with a
  bedroom column (bedroom + attached toilet / toilet pair) on each side. This is what makes 3 BHK and larger
  programmes plannable on plots with a 10-14 m frontage.
- **`preferences.spaciousness`**: `"standard"` (default) or `"generous"`. Generous raises the size ceiling of
  living, dining, kitchen, bedrooms, utility, store and foyer by 30% (toilets, parking, passages, the study and the
  pooja room stay standard). The planner, early gate, audit and scorer all use the same scaled limits.
- **Graduated fallback**: if no valid layout exists, smaller programmes are tried in turn (no extras → one bedroom
  fewer → ... → 1 BHK → 1 BHK without dining; finally with the master bedroom planned as an ordinary bedroom).
  The response carries `PROGRAM_DEGRADED`. The retries stop after 35 s in total.
