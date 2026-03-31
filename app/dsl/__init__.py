"""
CAD DSL Schema — Pydantic models for validated CAD operations.

This is the strict intermediate language between AI and the geometry engine.
The AI outputs JSON matching these schemas; we validate before executing.

Covers:
  - 2D Sketches (circle, rectangle, polygon, ellipse, triangle)
  - 3D Primitives (cylinder, box, sphere, cone, torus)
  - Modifiers (extrude, revolve, chamfer, fillet)
  - Boolean operations (union, subtract, intersect)
  - Mechanical parts (stepped shaft, flange, gear blank)
"""
from typing import List, Optional, Literal, Union
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════
# 2D Sketch Operations
# ═══════════════════════════════════════════════════════════════════════════

class SketchCircle(BaseModel):
    type: Literal["sketch_circle"] = "sketch_circle"
    radius: float = Field(..., gt=0, le=10000, description="Radius in mm")
    center: List[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)

class SketchRectangle(BaseModel):
    type: Literal["sketch_rectangle"] = "sketch_rectangle"
    width: float = Field(..., gt=0, le=10000, description="Width in mm")
    height: float = Field(..., gt=0, le=10000, description="Height in mm")
    center: List[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)

class SketchPolygon(BaseModel):
    type: Literal["sketch_polygon"] = "sketch_polygon"
    sides: int = Field(..., ge=3, le=100, description="Number of sides")
    radius: float = Field(..., gt=0, le=10000, description="Circumscribed radius in mm")
    center: List[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)

class SketchEllipse(BaseModel):
    type: Literal["sketch_ellipse"] = "sketch_ellipse"
    semi_major: float = Field(..., gt=0, le=10000, description="Semi-major axis in mm")
    semi_minor: float = Field(..., gt=0, le=10000, description="Semi-minor axis in mm")
    center: List[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)

class SketchTriangle(BaseModel):
    type: Literal["sketch_triangle"] = "sketch_triangle"
    base: float = Field(..., gt=0, le=10000, description="Base length in mm")
    height: float = Field(..., gt=0, le=10000, description="Height in mm")
    center: List[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)


# ═══════════════════════════════════════════════════════════════════════════
# 3D Primitive Operations
# ═══════════════════════════════════════════════════════════════════════════

class Extrude(BaseModel):
    type: Literal["extrude"] = "extrude"
    height: float = Field(..., gt=0, le=10000, description="Extrusion height in mm")

class Revolve(BaseModel):
    type: Literal["revolve"] = "revolve"
    angle: float = Field(default=360.0, gt=0, le=360, description="Revolution angle in degrees")
    axis: Literal["x", "y", "z"] = Field(default="y", description="Axis of revolution")

class Chamfer(BaseModel):
    type: Literal["chamfer"] = "chamfer"
    distance: float = Field(..., gt=0, le=1000, description="Chamfer distance in mm")

class Fillet(BaseModel):
    type: Literal["fillet"] = "fillet"
    radius: float = Field(..., gt=0, le=1000, description="Fillet radius in mm")

class CreateCylinder(BaseModel):
    type: Literal["create_cylinder"] = "create_cylinder"
    radius: float = Field(..., gt=0, le=10000)
    height: float = Field(..., gt=0, le=10000)

class CreateBox(BaseModel):
    type: Literal["create_box"] = "create_box"
    length: float = Field(..., gt=0, le=10000)
    width: float = Field(..., gt=0, le=10000)
    height: float = Field(..., gt=0, le=10000)

class CreateSphere(BaseModel):
    type: Literal["create_sphere"] = "create_sphere"
    radius: float = Field(..., gt=0, le=10000)

class CreateCone(BaseModel):
    type: Literal["create_cone"] = "create_cone"
    base_radius: float = Field(..., gt=0, le=10000)
    top_radius: float = Field(default=0.0, ge=0, le=10000)
    height: float = Field(..., gt=0, le=10000)

class CreateTorus(BaseModel):
    type: Literal["create_torus"] = "create_torus"
    major_radius: float = Field(..., gt=0, le=10000)
    minor_radius: float = Field(..., gt=0, le=10000)


# ═══════════════════════════════════════════════════════════════════════════
# Boolean Operations
# ═══════════════════════════════════════════════════════════════════════════

class BooleanSubtract(BaseModel):
    """Subtract a hole from the current solid (e.g., bore a hole in a cylinder)."""
    type: Literal["boolean_subtract"] = "boolean_subtract"
    tool_type: Literal["cylinder", "box", "sphere"] = Field(..., description="Shape of tool to subtract")
    radius: Optional[float] = Field(default=None, gt=0, le=10000, description="For cylinder/sphere")
    height: Optional[float] = Field(default=None, gt=0, le=10000, description="For cylinder/box")
    length: Optional[float] = Field(default=None, gt=0, le=10000, description="For box")
    width: Optional[float] = Field(default=None, gt=0, le=10000, description="For box")
    offset: List[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)


# ═══════════════════════════════════════════════════════════════════════════
# Mechanical Parts (High-Level)
# ═══════════════════════════════════════════════════════════════════════════

class ShaftStep(BaseModel):
    """One step of a stepped shaft."""
    diameter: float = Field(..., gt=0, le=10000, description="Diameter in mm")
    length: float = Field(..., gt=0, le=10000, description="Length in mm")

class CreateShaft(BaseModel):
    """Stepped shaft — multiple diameters along the axis."""
    type: Literal["create_shaft"] = "create_shaft"
    steps: List[ShaftStep] = Field(..., min_length=1, max_length=20)
    center_hole_diameter: Optional[float] = Field(default=None, ge=0, le=5000, description="Optional center bore / through hole")
    fillet_radius: Optional[float] = Field(default=None, ge=0, le=500, description="Fillet radius at step transitions")

class CreateFlange(BaseModel):
    """Simple circular flange with bolt holes."""
    type: Literal["create_flange"] = "create_flange"
    outer_diameter: float = Field(..., gt=0, le=10000)
    inner_diameter: float = Field(..., gt=0, le=10000)
    thickness: float = Field(..., gt=0, le=1000)
    bolt_circle_diameter: float = Field(..., gt=0, le=10000)
    bolt_hole_diameter: float = Field(..., gt=0, le=500)
    num_bolts: int = Field(..., ge=2, le=50)

class CreateGearBlank(BaseModel):
    """Gear blank (simplified — no involute teeth, just the blank disc with hub)."""
    type: Literal["create_gear_blank"] = "create_gear_blank"
    outer_diameter: float = Field(..., gt=0, le=10000)
    bore_diameter: float = Field(..., gt=0, le=5000)
    face_width: float = Field(..., gt=0, le=5000)
    num_teeth: int = Field(..., ge=6, le=500, description="Number of teeth (visual)")
    hub_diameter: Optional[float] = Field(default=None, gt=0, le=10000)
    hub_length: Optional[float] = Field(default=None, gt=0, le=5000)


# ═══════════════════════════════════════════════════════════════════════════
# Assembly / Multi-Feature Parts
# ═══════════════════════════════════════════════════════════════════════════

class AssemblyFeature(BaseModel):
    """A feature (boss, hole, pad) placed at a position on the assembly."""
    feature_type: Literal["boss_cylinder", "hole_through", "hole_blind", "pad_box"] = Field(...)
    diameter: Optional[float] = Field(default=None, gt=0, le=10000, description="For cylindrical features")
    height: Optional[float] = Field(default=None, gt=0, le=10000, description="Feature height/depth")
    length: Optional[float] = Field(default=None, gt=0, le=10000, description="For box pads")
    width: Optional[float] = Field(default=None, gt=0, le=10000, description="For box pads")
    position: List[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3,
                                  description="[x, y, z] center position relative to base body center")

class CreateAssembly(BaseModel):
    """
    Multi-feature part: a base body with positioned features (bosses, holes, pads).
    Use for parts like: plate with boss and mounting holes, housing with bores, etc.
    """
    type: Literal["create_assembly"] = "create_assembly"
    base_type: Literal["box", "cylinder"] = Field(..., description="Base body shape")
    base_length: Optional[float] = Field(default=None, gt=0, le=10000, description="For box base")
    base_width: Optional[float] = Field(default=None, gt=0, le=10000, description="For box base")
    base_height: float = Field(..., gt=0, le=10000, description="Base thickness/height")
    base_radius: Optional[float] = Field(default=None, gt=0, le=10000, description="For cylinder base")
    features: List[AssemblyFeature] = Field(default_factory=list, max_length=50)


# ═══════════════════════════════════════════════════════════════════════════
# Automotive / Additional Mechanical Parts
# ═══════════════════════════════════════════════════════════════════════════

class CreatePipe(BaseModel):
    """Hollow pipe / tube."""
    type: Literal["create_pipe"] = "create_pipe"
    outer_diameter: float = Field(..., gt=0, le=10000)
    inner_diameter: float = Field(..., gt=0, le=10000)
    length: float = Field(..., gt=0, le=10000)

class CreateLBracket(BaseModel):
    """L-shaped bracket."""
    type: Literal["create_l_bracket"] = "create_l_bracket"
    arm1_length: float = Field(..., gt=0, le=10000)
    arm2_length: float = Field(..., gt=0, le=10000)
    width: float = Field(..., gt=0, le=10000)
    thickness: float = Field(..., gt=0, le=1000)
    hole_diameter: Optional[float] = Field(default=None, gt=0, le=5000)

class CreateWasher(BaseModel):
    """Flat washer."""
    type: Literal["create_washer"] = "create_washer"
    outer_diameter: float = Field(..., gt=0, le=10000)
    inner_diameter: float = Field(..., gt=0, le=10000)
    thickness: float = Field(..., gt=0, le=1000)

class CreateBearingHousing(BaseModel):
    """Bearing housing / pillow block (simplified)."""
    type: Literal["create_bearing_housing"] = "create_bearing_housing"
    bore_diameter: float = Field(..., gt=0, le=10000, description="Bearing bore")
    outer_width: float = Field(..., gt=0, le=10000, description="Housing block width")
    outer_height: float = Field(..., gt=0, le=10000, description="Housing block height")
    housing_length: float = Field(..., gt=0, le=10000, description="Length along shaft axis")
    bolt_hole_diameter: Optional[float] = Field(default=None, gt=0, le=500)
    bolt_spacing: Optional[float] = Field(default=None, gt=0, le=10000)


# ═══════════════════════════════════════════════════════════════════════════
# Union of ALL operation types
# ═══════════════════════════════════════════════════════════════════════════

Operation = Union[
    # 2D sketches
    SketchCircle, SketchRectangle, SketchPolygon, SketchEllipse, SketchTriangle,
    # Modifiers
    Extrude, Revolve, Chamfer, Fillet,
    # 3D primitives
    CreateCylinder, CreateBox, CreateSphere, CreateCone, CreateTorus,
    # Boolean
    BooleanSubtract,
    # Mechanical
    CreateShaft, CreateFlange, CreateGearBlank,
    # Assembly / multi-feature
    CreateAssembly,
    # Automotive / additional mechanical
    CreatePipe, CreateLBracket, CreateWasher, CreateBearingHousing,
]


# ═══════════════════════════════════════════════════════════════════════════
# Top-level DSL Document
# ═══════════════════════════════════════════════════════════════════════════

class CADScript(BaseModel):
    """Top-level CAD DSL script with a list of operations."""
    operations: List[Operation] = Field(..., min_length=1, max_length=50)
    units: Literal["mm", "cm", "m", "inch"] = Field(default="mm")
    description: Optional[str] = Field(default=None, description="Human-readable summary")

