"""
Validation Layer — validates and sanitizes DSL before geometry execution.
This is the safety net between AI output and the CAD engine.

Checks:
  - Valid JSON structure
  - Known operation types
  - Logical operation sequencing
  - Pydantic schema validation (types, ranges, constraints)
  - Mechanical part sanity (e.g., bore < outer diameter)
"""
from typing import List
from app.dsl import CADScript
import json


# ─── Known operation types ─────────────────────────────────────────────────

SKETCH_TYPES = {"sketch_circle", "sketch_rectangle", "sketch_polygon", "sketch_ellipse", "sketch_triangle"}
SOLID_TYPES = {"create_cylinder", "create_box", "create_sphere", "create_cone", "create_torus"}
MECHANICAL_TYPES = {"create_shaft", "create_flange", "create_gear_blank", "create_assembly",
                    "create_pipe", "create_l_bracket", "create_washer", "create_bearing_housing"}
MODIFIER_TYPES = {"extrude", "revolve", "chamfer", "fillet"}
BOOLEAN_TYPES = {"boolean_subtract"}
ALL_TYPES = SKETCH_TYPES | SOLID_TYPES | MECHANICAL_TYPES | MODIFIER_TYPES | BOOLEAN_TYPES

# Types that produce a solid shape
SOLID_PRODUCING = SOLID_TYPES | MECHANICAL_TYPES | {"extrude", "revolve"}


def validate_raw_json(raw: str) -> dict:
    """Parse raw JSON string and do basic structure check."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"AI returned invalid JSON: {e}")

    if "operations" not in data:
        raise ValueError("DSL missing 'operations' key")

    if not isinstance(data["operations"], list) or len(data["operations"]) == 0:
        raise ValueError("DSL 'operations' must be a non-empty list")

    return data


def validate_operation_sequence(operations: List[dict]) -> None:
    """Check that the sequence of operations makes logical sense."""
    # Types that produce a solid body
    solid_producing = SOLID_TYPES | MECHANICAL_TYPES | {"extrude", "revolve"}

    for i, op in enumerate(operations):
        op_type = op.get("type", "")

        # Reject unknown operations
        if op_type not in ALL_TYPES:
            raise ValueError(f"Unknown operation type at index {i}: '{op_type}'")

        # Extrude/Revolve must come after a sketch or solid
        if op_type in {"extrude", "revolve"} and i == 0:
            raise ValueError(f"'{op_type}' at index {i} requires a preceding sketch operation")

        if op_type in {"extrude", "revolve"} and i > 0:
            prev_type = operations[i - 1].get("type", "")
            if prev_type not in SKETCH_TYPES and prev_type not in solid_producing:
                raise ValueError(
                    f"'{op_type}' at index {i} must follow a sketch or solid, "
                    f"but follows '{prev_type}'"
                )

        # Chamfer/Fillet must come after something that produces a solid
        if op_type in {"chamfer", "fillet"} and i == 0:
            raise ValueError(f"'{op_type}' at index {i} requires a preceding solid")

        if op_type in {"chamfer", "fillet"} and i > 0:
            # Walk back to find a solid-producing operation
            has_solid = any(
                operations[j].get("type", "") in solid_producing
                for j in range(i)
            )
            if not has_solid:
                raise ValueError(f"'{op_type}' at index {i} requires a preceding solid-producing operation")

        # Boolean subtract must come after a solid
        if op_type == "boolean_subtract" and i == 0:
            raise ValueError(f"'boolean_subtract' at index {i} requires a preceding solid")

        if op_type == "boolean_subtract" and i > 0:
            has_solid = any(
                operations[j].get("type", "") in solid_producing
                for j in range(i)
            )
            if not has_solid:
                raise ValueError(f"'boolean_subtract' at index {i} requires a preceding solid-producing operation")


def validate_mechanical_sanity(data: dict) -> None:
    """Check mechanical part-specific constraints."""
    for i, op in enumerate(data["operations"]):
        op_type = op.get("type", "")

        if op_type == "create_flange":
            if op.get("inner_diameter", 0) >= op.get("outer_diameter", 1):
                raise ValueError(f"Flange at index {i}: inner_diameter must be < outer_diameter")
            if op.get("bolt_circle_diameter", 0) >= op.get("outer_diameter", 1):
                raise ValueError(f"Flange at index {i}: bolt_circle_diameter must be < outer_diameter")
            if op.get("bolt_circle_diameter", 0) <= op.get("inner_diameter", 0):
                raise ValueError(f"Flange at index {i}: bolt_circle_diameter must be > inner_diameter")

        if op_type == "create_gear_blank":
            if op.get("bore_diameter", 0) >= op.get("outer_diameter", 1):
                raise ValueError(f"Gear blank at index {i}: bore_diameter must be < outer_diameter")

        if op_type == "create_shaft":
            steps = op.get("steps", [])
            center_hole = op.get("center_hole_diameter", 0) or 0
            for j, step in enumerate(steps):
                if center_hole >= step.get("diameter", 1):
                    raise ValueError(
                        f"Shaft step {j}: center_hole_diameter ({center_hole}) "
                        f"must be < step diameter ({step.get('diameter')})"
                    )

        if op_type == "create_torus":
            if op.get("minor_radius", 0) >= op.get("major_radius", 1):
                raise ValueError(f"Torus at index {i}: minor_radius must be < major_radius")

        if op_type == "create_pipe":
            if op.get("inner_diameter", 0) >= op.get("outer_diameter", 1):
                raise ValueError(f"Pipe at index {i}: inner_diameter must be < outer_diameter")

        if op_type == "create_washer":
            if op.get("inner_diameter", 0) >= op.get("outer_diameter", 1):
                raise ValueError(f"Washer at index {i}: inner_diameter must be < outer_diameter")


def validate_dsl(raw_json: str) -> CADScript:
    """
    Full validation pipeline:
    1. Parse JSON
    2. Check operation sequence logic
    3. Check mechanical sanity
    4. Validate with Pydantic schema (types, ranges, constraints)
    """
    # Step 1: Raw JSON parse
    data = validate_raw_json(raw_json)

    # Step 2: Sequence logic check
    validate_operation_sequence(data["operations"])

    # Step 3: Mechanical sanity check
    validate_mechanical_sanity(data)

    # Step 4: Pydantic validation (handles type checking, range clamping, etc.)
    try:
        script = CADScript(**data)
    except Exception as e:
        raise ValueError(f"DSL schema validation failed: {e}")

    return script

