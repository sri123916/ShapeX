"""
ShapeX Advanced Dataset Generator v2.0 — Plugin-Based, Assembly-Level, Constraint-Aware

Architecture:
  - Plugin registry: any generator class decorated with @register_plugin auto-registers
  - Constraint engine: generates inter-parameter constraints (concentric, fit, bolt-pattern)
  - Assembly combiner: composes multi-part assemblies from single-part generators
  - Multi-op sequences: sketch → extrude → fillet → boolean chains
  - Prompt variation engine: 10+ templates per shape type with industry jargon
  - OpenCASCADE metadata: topology hints (face_count, edge_loops, etc.)
  - Validation: every sample checked against Pydantic DSL schema before output

Usage:
    from app.ai.dataset_generator import generate_dataset
    generate_dataset("training_data/cad_dataset.jsonl", count=2000)

    # Or use the plugin system directly:
    from app.ai.dataset_generator import PluginRegistry
    registry = PluginRegistry()
    registry.load_all()
    sample = registry.generate_one()
"""
import json
import os
import random
import math
import copy
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

# ═══════════════════════════════════════════════════════════════════════════
# System prompt for fine-tuned model
# ═══════════════════════════════════════════════════════════════════════════

FT_SYSTEM_PROMPT = (
    "You are a mechanical CAD assistant. Convert the user's natural language "
    "description into a strict JSON CAD DSL. Output ONLY valid JSON with an "
    "'operations' array, optional 'units' (default 'mm'), and 'description'. "
    "Supported types: sketch_circle, sketch_rectangle, sketch_polygon, "
    "sketch_ellipse, sketch_triangle, extrude, revolve, chamfer, fillet, "
    "create_cylinder, create_box, create_sphere, create_cone, create_torus, "
    "boolean_subtract, create_shaft, create_flange, create_gear_blank, "
    "create_assembly, create_pipe, create_l_bracket, create_washer, "
    "create_bearing_housing. Convert diameters to radii. Use mm."
)


# ═══════════════════════════════════════════════════════════════════════════
# Utility Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _r(low: float, high: float, step: float = 1.0) -> float:
    """Random number in range, rounded to step."""
    return round(random.uniform(low, high) / step) * step


def _pick(*choices):
    """Pick one at random."""
    return random.choice(choices)


def _vary(prompt_templates: List[str], **kwargs) -> str:
    """Pick a random prompt template and fill in keyword args."""
    tmpl = random.choice(prompt_templates)
    return tmpl.format(**kwargs)


# ═══════════════════════════════════════════════════════════════════════════
# Constraint Types (for constraint-aware generation)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Constraint:
    """A geometric/mechanical constraint between parameters."""
    name: str                      # e.g., "concentric", "clearance_fit"
    description: str               # human-readable
    params: Dict[str, Any] = field(default_factory=dict)


def concentric(inner_d: float, outer_d: float) -> Constraint:
    """Inner feature concentric with and smaller than outer feature."""
    return Constraint(
        name="concentric",
        description=f"Inner D{inner_d} concentric within outer D{outer_d}",
        params={"inner_diameter": inner_d, "outer_diameter": outer_d,
                "clearance": round(outer_d - inner_d, 2)},
    )


def clearance_fit(shaft_d: float, hole_d: float) -> Constraint:
    """Hole slightly larger than shaft (H7/f6 style)."""
    return Constraint(
        name="clearance_fit",
        description=f"Clearance fit: shaft D{shaft_d} in hole D{hole_d}",
        params={"shaft_diameter": shaft_d, "hole_diameter": hole_d,
                "clearance": round(hole_d - shaft_d, 3)},
    )


def interference_fit(shaft_d: float, bore_d: float) -> Constraint:
    """Shaft slightly larger than bore (press fit)."""
    return Constraint(
        name="interference_fit",
        description=f"Interference fit: shaft D{shaft_d} in bore D{bore_d}",
        params={"shaft_diameter": shaft_d, "bore_diameter": bore_d,
                "interference": round(shaft_d - bore_d, 3)},
    )


def bolt_circle_pattern(pcd: float, hole_d: float, n: int) -> Constraint:
    """Bolt holes evenly spaced on a pitch circle."""
    positions = []
    for i in range(n):
        angle = 2 * math.pi * i / n
        positions.append([
            round(pcd / 2 * math.cos(angle), 2),
            round(pcd / 2 * math.sin(angle), 2),
        ])
    return Constraint(
        name="bolt_circle_pattern",
        description=f"{n}x D{hole_d} holes on PCD {pcd}",
        params={"pcd": pcd, "hole_diameter": hole_d, "count": n,
                "positions": positions},
    )


def coaxial(d1: float, l1: float, d2: float, l2: float) -> Constraint:
    """Two cylindrical features sharing the same axis."""
    return Constraint(
        name="coaxial",
        description=f"Coaxial: D{d1}xL{l1} and D{d2}xL{l2}",
        params={"d1": d1, "l1": l1, "d2": d2, "l2": l2},
    )


def symmetric_pair(offset: float, feature_d: float) -> Constraint:
    """Two identical features placed symmetrically about center."""
    return Constraint(
        name="symmetric_pair",
        description=f"Symmetric pair of D{feature_d} at +/-{offset}",
        params={"offset": offset, "diameter": feature_d},
    )


# ═══════════════════════════════════════════════════════════════════════════
# OpenCASCADE Metadata (topology hints for future OCC integration)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class OCCMetadata:
    """Topology hints that would map to OpenCASCADE operations."""
    occ_api_calls: List[str] = field(default_factory=list)
    estimated_faces: int = 0
    estimated_edges: int = 0
    topology_type: str = "solid"  # "solid", "shell", "wire", "compound"
    boolean_ops: int = 0
    fillet_count: int = 0
    chamfer_count: int = 0


def _occ_meta_cylinder(r: float, h: float) -> OCCMetadata:
    return OCCMetadata(
        occ_api_calls=[f"BRepPrimAPI_MakeCylinder({r}, {h})"],
        estimated_faces=3, estimated_edges=3, topology_type="solid",
    )


def _occ_meta_box(l: float, w: float, h: float) -> OCCMetadata:
    return OCCMetadata(
        occ_api_calls=[f"BRepPrimAPI_MakeBox({l}, {w}, {h})"],
        estimated_faces=6, estimated_edges=12, topology_type="solid",
    )


def _occ_meta_sphere(r: float) -> OCCMetadata:
    return OCCMetadata(
        occ_api_calls=[f"BRepPrimAPI_MakeSphere({r})"],
        estimated_faces=1, estimated_edges=0, topology_type="solid",
    )


def _occ_meta_shaft(steps: list, bore: Optional[float] = None) -> OCCMetadata:
    calls = []
    for s in steps:
        calls.append(f"BRepPrimAPI_MakeCylinder({s['diameter']/2}, {s['length']})")
    if len(steps) > 1:
        calls.append(f"BRepAlgoAPI_Fuse (x{len(steps)-1} unions)")
    if bore:
        calls.append(f"BRepAlgoAPI_Cut (bore D{bore})")
    return OCCMetadata(
        occ_api_calls=calls,
        estimated_faces=3 * len(steps) + (3 if bore else 0),
        estimated_edges=3 * len(steps) + (2 if bore else 0),
        boolean_ops=(len(steps) - 1) + (1 if bore else 0),
        topology_type="solid",
    )


def _occ_meta_assembly(base_type: str, features: list) -> OCCMetadata:
    calls = []
    if base_type == "box":
        calls.append("BRepPrimAPI_MakeBox (base)")
    else:
        calls.append("BRepPrimAPI_MakeCylinder (base)")
    bools = 0
    for f in features:
        ft = f.get("feature_type", "")
        if "hole" in ft:
            calls.append(f"BRepAlgoAPI_Cut (hole D{f.get('diameter', '?')})")
            bools += 1
        elif "boss" in ft:
            calls.append(f"BRepAlgoAPI_Fuse (boss D{f.get('diameter', '?')})")
            bools += 1
        elif "pad" in ft:
            calls.append(f"BRepAlgoAPI_Fuse (pad)")
            bools += 1
    n_feat = len(features)
    return OCCMetadata(
        occ_api_calls=calls,
        estimated_faces=6 + 3 * n_feat,
        estimated_edges=12 + 3 * n_feat,
        boolean_ops=bools,
        topology_type="solid",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Plugin Base Class & Registry
# ═══════════════════════════════════════════════════════════════════════════

class GeneratorPlugin(ABC):
    """
    Base class for all dataset generator plugins.

    Each plugin generates (prompt, dsl, constraints, occ_metadata) tuples.
    """
    name: str = "base"
    weight: int = 5            # Higher = more samples of this type
    category: str = "basic"    # "basic", "mechanical", "assembly", "heavy_equipment", "multi_op"
    tags: List[str] = []

    @abstractmethod
    def generate(self) -> Tuple[str, dict, List[Constraint], OCCMetadata]:
        """
        Generate one training sample.

        Returns:
            (prompt_text, dsl_dict, constraints_list, occ_metadata)
        """
        ...


# Global plugin registry
_PLUGIN_REGISTRY: List[GeneratorPlugin] = []
_PLUGIN_WEIGHTS: List[int] = []


def register_plugin(cls):
    """Decorator: auto-register a GeneratorPlugin subclass."""
    instance = cls()
    _PLUGIN_REGISTRY.append(instance)
    _PLUGIN_WEIGHTS.append(instance.weight)
    return cls


class PluginRegistry:
    """Manage and query registered generator plugins."""

    def __init__(self):
        self.plugins = _PLUGIN_REGISTRY
        self.weights = _PLUGIN_WEIGHTS

    def load_all(self):
        """Force-load all plugins (they auto-register via decorator)."""
        pass  # Already loaded at import time

    def list_plugins(self) -> List[dict]:
        return [
            {"name": p.name, "category": p.category, "weight": p.weight, "tags": p.tags}
            for p in self.plugins
        ]

    def generate_one(self) -> dict:
        """Generate one full training sample with metadata."""
        plugin = random.choices(self.plugins, weights=self.weights, k=1)[0]
        prompt, dsl, constraints, occ = plugin.generate()
        return _build_sample(prompt, dsl, constraints, occ, plugin.name, plugin.category)

    def generate_by_category(self, category: str) -> dict:
        filtered = [(p, w) for p, w in zip(self.plugins, self.weights)
                     if p.category == category]
        if not filtered:
            raise ValueError(f"No plugins in category '{category}'")
        plugins, weights = zip(*filtered)
        plugin = random.choices(plugins, weights=weights, k=1)[0]
        prompt, dsl, constraints, occ = plugin.generate()
        return _build_sample(prompt, dsl, constraints, occ, plugin.name, plugin.category)


def _build_sample(prompt: str, dsl: dict, constraints: List[Constraint],
                   occ: OCCMetadata, plugin_name: str, category: str) -> dict:
    """Build the final training sample dict."""
    # Core training messages (for OpenAI fine-tune format)
    messages = [
        {"role": "system", "content": FT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": json.dumps(dsl, separators=(",", ":"))},
    ]

    # Extended metadata (not sent to fine-tune, but useful for analysis/debugging)
    metadata = {
        "plugin": plugin_name,
        "category": category,
        "constraints": [
            {"name": c.name, "description": c.description, "params": c.params}
            for c in constraints
        ],
        "occ_hints": {
            "api_calls": occ.occ_api_calls,
            "estimated_faces": occ.estimated_faces,
            "estimated_edges": occ.estimated_edges,
            "topology": occ.topology_type,
            "boolean_ops": occ.boolean_ops,
        },
    }

    return {"messages": messages, "metadata": metadata}


# ═══════════════════════════════════════════════════════════════════════════
#
#   P L U G I N S
#
#   Each @register_plugin class is a self-contained generator.
#   Add new shape types by creating a new class — zero other changes needed.
#
# ═══════════════════════════════════════════════════════════════════════════


# ─── Basic 3D Primitives ─────────────────────────────────────────────────

@register_plugin
class CylinderPlugin(GeneratorPlugin):
    name = "cylinder"
    weight = 8
    category = "basic"
    tags = ["3d", "primitive", "round"]

    def generate(self):
        d = _r(10, 500, 5)
        h = _r(10, 1000, 5)
        r = d / 2
        prompt = _vary([
            "Create a cylinder with diameter {d}mm and height {h}mm",
            "Cylinder: {d}mm dia, {h}mm tall",
            "Make a cylinder of diameter {d} and length {h}",
            "Cylindrical rod {d}mm diameter {h}mm long",
            "Round bar, diameter {d} length {h}",
            "CYL D{d} x L{h}",
            "I need a cylinder, {d} millimeter diameter, {h} millimeters high",
            "Please generate a cylindrical shape with {d}mm OD and {h}mm length",
            "Cylinder part: OD={d}, length={h}",
            "Create a round rod {d}mm x {h}mm",
        ], d=d, h=h)
        dsl = {
            "operations": [{"type": "create_cylinder", "radius": r, "height": h}],
            "units": "mm",
            "description": f"Cylinder: D{d}mm x L{h}mm",
        }
        return prompt, dsl, [], _occ_meta_cylinder(r, h)


@register_plugin
class BoxPlugin(GeneratorPlugin):
    name = "box"
    weight = 6
    category = "basic"
    tags = ["3d", "primitive", "rectangular"]

    def generate(self):
        l, w, h = _r(10, 500, 5), _r(10, 500, 5), _r(5, 300, 5)
        prompt = _vary([
            "Create a box {l}x{w}x{h}mm",
            "Box: length {l}, width {w}, height {h}",
            "Rectangular block {l}mm by {w}mm by {h}mm",
            "Make a {l}x{w}x{h} block",
            "Block shape: L={l}, W={w}, H={h} mm",
            "Rectangular prism {l} x {w} x {h} millimeters",
            "Create a solid block {l}mm long, {w}mm wide, {h}mm tall",
            "BOX {l}x{w}x{h}",
        ], l=l, w=w, h=h)
        dsl = {
            "operations": [{"type": "create_box", "length": l, "width": w, "height": h}],
            "units": "mm",
            "description": f"Box: {l}x{w}x{h}mm",
        }
        return prompt, dsl, [], _occ_meta_box(l, w, h)


@register_plugin
class CubePlugin(GeneratorPlugin):
    name = "cube"
    weight = 3
    category = "basic"
    tags = ["3d", "primitive", "rectangular", "symmetric"]

    def generate(self):
        s = _r(10, 200, 5)
        prompt = _vary([
            "Create a cube with side {s}mm",
            "Cube {s}mm",
            "Make a {s}mm cube",
            "{s}mm cubic block",
            "Equal-sided box {s}x{s}x{s}",
        ], s=s)
        dsl = {
            "operations": [{"type": "create_box", "length": s, "width": s, "height": s}],
            "units": "mm",
            "description": f"Cube: {s}mm",
        }
        return prompt, dsl, [], _occ_meta_box(s, s, s)


@register_plugin
class SpherePlugin(GeneratorPlugin):
    name = "sphere"
    weight = 4
    category = "basic"
    tags = ["3d", "primitive", "round"]

    def generate(self):
        d = _r(10, 300, 5)
        r = d / 2
        prompt = _vary([
            "Create a sphere with radius {r}mm",
            "Sphere diameter {d}mm",
            "Make a ball of radius {r}",
            "Sphere: {d}mm diameter",
            "Spherical body, D={d}",
            "Ball bearing ball {d}mm",
        ], d=d, r=r)
        dsl = {
            "operations": [{"type": "create_sphere", "radius": r}],
            "units": "mm",
            "description": f"Sphere: D{d}mm",
        }
        return prompt, dsl, [], _occ_meta_sphere(r)


@register_plugin
class ConePlugin(GeneratorPlugin):
    name = "cone"
    weight = 3
    category = "basic"
    tags = ["3d", "primitive", "round", "tapered"]

    def generate(self):
        br = _r(10, 200, 5)
        tr = _r(0, br * 0.6, 2)
        h = _r(20, 400, 5)
        prompt = _vary([
            "Cone with base radius {br}mm, top radius {tr}mm, height {h}mm",
            "Frustum: base {br}mm, top {tr}mm, height {h}mm",
            "Tapered cylinder base R{br} top R{tr} height {h}",
            "Create a cone base_radius={br} top_radius={tr} height={h}",
            "Conical shape: bottom D{bd}mm, top D{td}mm, {h}mm tall",
        ], br=br, tr=tr, h=h, bd=br*2, td=tr*2)
        dsl = {
            "operations": [{"type": "create_cone", "base_radius": br, "top_radius": tr, "height": h}],
            "units": "mm",
            "description": f"Cone: base R{br}mm, top R{tr}mm, H{h}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeCone({br}, {tr}, {h})"],
            estimated_faces=3 if tr > 0 else 2, estimated_edges=3, topology_type="solid",
        )


@register_plugin
class TorusPlugin(GeneratorPlugin):
    name = "torus"
    weight = 3
    category = "basic"
    tags = ["3d", "primitive", "round"]

    def generate(self):
        major = _r(20, 200, 5)
        minor = _r(3, major * 0.4, 2)
        prompt = _vary([
            "Create a torus with major radius {R}mm and minor radius {r}mm",
            "Torus: R={R}, r={r}",
            "Donut shape major {R}mm minor {r}mm",
            "Ring: major radius {R}, minor radius {r}",
            "O-ring profile: major {R}mm, tube {r}mm",
            "Toroidal body R{R}/r{r}",
        ], R=major, r=minor)
        dsl = {
            "operations": [{"type": "create_torus", "major_radius": major, "minor_radius": minor}],
            "units": "mm",
            "description": f"Torus: R{major}mm, r{minor}mm",
        }
        return prompt, dsl, [concentric(minor * 2, major * 2)], OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeTorus({major}, {minor})"],
            estimated_faces=1, estimated_edges=0, topology_type="solid",
        )


# ─── 2D Sketches ─────────────────────────────────────────────────────────

@register_plugin
class SketchCirclePlugin(GeneratorPlugin):
    name = "sketch_circle"
    weight = 3
    category = "basic"
    tags = ["2d", "sketch", "round"]

    def generate(self):
        r = _r(5, 200, 2)
        prompt = _vary([
            "Draw a circle with radius {r}mm",
            "Sketch circle radius {r}",
            "2D circle of radius {r}mm",
            "Circle R={r}",
        ], r=r)
        dsl = {
            "operations": [{"type": "sketch_circle", "radius": r, "center": [0, 0]}],
            "units": "mm", "description": f"Circle: R{r}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[f"GC_MakeCircle(gp_Ax2(), {r})"],
            estimated_faces=0, estimated_edges=1, topology_type="wire",
        )


@register_plugin
class SketchRectanglePlugin(GeneratorPlugin):
    name = "sketch_rectangle"
    weight = 3
    category = "basic"
    tags = ["2d", "sketch", "rectangular"]

    def generate(self):
        w, h = _r(10, 400, 5), _r(10, 400, 5)
        prompt = _vary([
            "Draw a rectangle {w}x{h}mm",
            "Sketch a rectangle width {w} height {h}",
            "2D rectangle {w}mm by {h}mm",
            "Rectangle W={w} H={h}",
        ], w=w, h=h)
        dsl = {
            "operations": [{"type": "sketch_rectangle", "width": w, "height": h, "center": [0, 0]}],
            "units": "mm", "description": f"Rectangle: {w}x{h}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=["BRepBuilderAPI_MakeWire (4 edges)"],
            estimated_faces=0, estimated_edges=4, topology_type="wire",
        )


@register_plugin
class SketchPolygonPlugin(GeneratorPlugin):
    name = "sketch_polygon"
    weight = 2
    category = "basic"
    tags = ["2d", "sketch"]

    def generate(self):
        sides = random.randint(3, 12)
        r = _r(10, 150, 5)
        names = {3: "triangle", 5: "pentagon", 6: "hexagon", 8: "octagon"}
        shape_name = names.get(sides, f"{sides}-sided polygon")
        prompt = _vary([
            "Draw a {name} with radius {r}mm",
            "Sketch a regular {name} circumscribed radius {r}",
            "Create a {sides}-sided polygon radius {r}mm",
        ], name=shape_name, sides=sides, r=r)
        dsl = {
            "operations": [{"type": "sketch_polygon", "sides": sides, "radius": r, "center": [0, 0]}],
            "units": "mm", "description": f"{sides}-sided polygon: R{r}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[f"BRepBuilderAPI_MakeWire ({sides} edges)"],
            estimated_faces=0, estimated_edges=sides, topology_type="wire",
        )


@register_plugin
class SketchEllipsePlugin(GeneratorPlugin):
    name = "sketch_ellipse"
    weight = 2
    category = "basic"
    tags = ["2d", "sketch", "round"]

    def generate(self):
        a = _r(15, 200, 5)
        b = _r(5, a - 2, 3)
        prompt = _vary([
            "Draw an ellipse with semi-major {a}mm and semi-minor {b}mm",
            "Sketch ellipse: major axis {a}, minor axis {b}",
            "Oval shape {a}x{b}mm",
        ], a=a, b=b)
        dsl = {
            "operations": [{"type": "sketch_ellipse", "semi_major": a, "semi_minor": b, "center": [0, 0]}],
            "units": "mm", "description": f"Ellipse: {a}x{b}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[f"GC_MakeEllipse(gp_Ax2(), {a}, {b})"],
            estimated_faces=0, estimated_edges=1, topology_type="wire",
        )


# ─── Multi-Operation Sequences (sketch → extrude → modify) ──────────────

@register_plugin
class ExtrudedRectanglePlugin(GeneratorPlugin):
    name = "extruded_rectangle"
    weight = 5
    category = "multi_op"
    tags = ["3d", "multi_op", "extrude"]

    def generate(self):
        w, h = _r(10, 200, 5), _r(10, 200, 5)
        eh = _r(10, 300, 5)
        prompt = _vary([
            "Create a rectangle {w}x{h}mm and extrude it {eh}mm",
            "Sketch rectangle {w} by {h} then extrude height {eh}",
            "Extruded rectangle: {w}x{h}mm, depth {eh}mm",
            "Draw {w}x{h} rectangle, extrude to {eh}mm",
            "Rectangular extrusion {w}x{h} base, {eh} tall",
        ], w=w, h=h, eh=eh)
        dsl = {
            "operations": [
                {"type": "sketch_rectangle", "width": w, "height": h, "center": [0, 0]},
                {"type": "extrude", "height": eh},
            ],
            "units": "mm",
            "description": f"Extruded rectangle: {w}x{h}mm, H{eh}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[
                f"BRepBuilderAPI_MakeWire (rect {w}x{h})",
                f"BRepBuilderAPI_MakeFace (from wire)",
                f"BRepPrimAPI_MakePrism (height {eh})",
            ],
            estimated_faces=6, estimated_edges=12, topology_type="solid",
        )


@register_plugin
class ExtrudedCirclePlugin(GeneratorPlugin):
    name = "extruded_circle"
    weight = 4
    category = "multi_op"
    tags = ["3d", "multi_op", "extrude", "round"]

    def generate(self):
        r = _r(5, 150, 5)
        eh = _r(10, 300, 5)
        prompt = _vary([
            "Sketch a circle radius {r}mm and extrude {eh}mm",
            "Circle R{r} extruded to {eh}mm height",
            "Create an extruded circle: radius {r}, height {eh}",
            "Draw circle R={r} then extrude {eh}",
        ], r=r, eh=eh)
        dsl = {
            "operations": [
                {"type": "sketch_circle", "radius": r, "center": [0, 0]},
                {"type": "extrude", "height": eh},
            ],
            "units": "mm",
            "description": f"Extruded circle: R{r}mm, H{eh}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[
                f"GC_MakeCircle(gp_Ax2(), {r})",
                f"BRepBuilderAPI_MakeFace (from wire)",
                f"BRepPrimAPI_MakePrism (height {eh})",
            ],
            estimated_faces=3, estimated_edges=3, topology_type="solid",
        )


@register_plugin
class ExtrudedHexagonPlugin(GeneratorPlugin):
    name = "extruded_hexagon"
    weight = 3
    category = "multi_op"
    tags = ["3d", "multi_op", "extrude", "polygon"]

    def generate(self):
        r = _r(8, 80, 2)
        eh = _r(5, 100, 5)
        prompt = _vary([
            "Create a hexagonal prism radius {r}mm height {eh}mm",
            "Hexagon R{r} extruded to {eh}mm",
            "Hex bolt head: radius {r}, height {eh}",
            "Sketch hexagon radius {r} and extrude {eh}",
        ], r=r, eh=eh)
        dsl = {
            "operations": [
                {"type": "sketch_polygon", "sides": 6, "radius": r, "center": [0, 0]},
                {"type": "extrude", "height": eh},
            ],
            "units": "mm",
            "description": f"Hexagonal prism: R{r}mm, H{eh}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[
                f"BRepBuilderAPI_MakeWire (hexagon R{r})",
                f"BRepPrimAPI_MakePrism (height {eh})",
            ],
            estimated_faces=8, estimated_edges=18, topology_type="solid",
        )


@register_plugin
class CylinderWithHolePlugin(GeneratorPlugin):
    """Cylinder + boolean subtract = hollow cylinder."""
    name = "cylinder_with_hole"
    weight = 5
    category = "multi_op"
    tags = ["3d", "multi_op", "boolean", "round"]

    def generate(self):
        od = _r(30, 300, 5)
        r = od / 2
        h = _r(20, 500, 10)
        hole_d = _r(5, od * 0.7, 2)
        hole_r = hole_d / 2
        prompt = _vary([
            "Cylinder diameter {od}mm height {h}mm with a {hd}mm center hole",
            "Hollow cylinder: OD {od}, ID {hd}, length {h}",
            "Create a tube: outer {od}mm, bore {hd}mm, long {h}mm",
            "Cylinder D{od} L{h} with through-hole D{hd}",
        ], od=od, h=h, hd=hole_d)
        dsl = {
            "operations": [
                {"type": "create_cylinder", "radius": r, "height": h},
                {"type": "boolean_subtract", "tool_type": "cylinder",
                 "radius": hole_r, "height": h, "offset": [0, 0, 0]},
            ],
            "units": "mm",
            "description": f"Hollow cylinder: OD{od}mm, bore D{hole_d}mm, L{h}mm",
        }
        return prompt, dsl, [concentric(hole_d, od)], OCCMetadata(
            occ_api_calls=[
                f"BRepPrimAPI_MakeCylinder({r}, {h})",
                f"BRepPrimAPI_MakeCylinder({hole_r}, {h}) [tool]",
                "BRepAlgoAPI_Cut (subtract bore)",
            ],
            estimated_faces=4, estimated_edges=4, boolean_ops=1, topology_type="solid",
        )


@register_plugin
class CylinderWithFilletPlugin(GeneratorPlugin):
    """Cylinder + fillet on edges."""
    name = "cylinder_with_fillet"
    weight = 3
    category = "multi_op"
    tags = ["3d", "multi_op", "fillet", "round"]

    def generate(self):
        d = _r(20, 200, 5)
        r = d / 2
        h = _r(20, 300, 5)
        fr = _r(1, min(r * 0.3, h * 0.3), 0.5)
        prompt = _vary([
            "Cylinder D{d} H{h} with fillet radius {fr}mm",
            "Create a cylinder {d}mm dia {h}mm tall, fillet R{fr}",
            "Round cylinder D{d}xH{h} with R{fr} edge fillets",
        ], d=d, h=h, fr=fr)
        dsl = {
            "operations": [
                {"type": "create_cylinder", "radius": r, "height": h},
                {"type": "fillet", "radius": fr},
            ],
            "units": "mm",
            "description": f"Cylinder D{d}xH{h}mm, fillet R{fr}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[
                f"BRepPrimAPI_MakeCylinder({r}, {h})",
                f"BRepFilletAPI_MakeFillet (R{fr})",
            ],
            estimated_faces=5, estimated_edges=4, fillet_count=2, topology_type="solid",
        )


@register_plugin
class BoxWithChamferPlugin(GeneratorPlugin):
    """Box + chamfer on edges."""
    name = "box_with_chamfer"
    weight = 3
    category = "multi_op"
    tags = ["3d", "multi_op", "chamfer"]

    def generate(self):
        l, w, h = _r(20, 200, 5), _r(20, 200, 5), _r(10, 100, 5)
        cd = _r(1, min(l, w, h) * 0.2, 0.5)
        prompt = _vary([
            "Box {l}x{w}x{h}mm with {cd}mm chamfer",
            "Create a block {l}x{w}x{h} with chamfered edges {cd}mm",
            "Rectangular block {l}x{w}x{h}, chamfer distance {cd}",
        ], l=l, w=w, h=h, cd=cd)
        dsl = {
            "operations": [
                {"type": "create_box", "length": l, "width": w, "height": h},
                {"type": "chamfer", "distance": cd},
            ],
            "units": "mm",
            "description": f"Box {l}x{w}x{h}mm, chamfer {cd}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[
                f"BRepPrimAPI_MakeBox({l}, {w}, {h})",
                f"BRepFilletAPI_MakeChamfer (dist {cd})",
            ],
            estimated_faces=6 + 12, estimated_edges=24, chamfer_count=12, topology_type="solid",
        )


# ─── Mechanical Parts ────────────────────────────────────────────────────

@register_plugin
class SteppedShaftPlugin(GeneratorPlugin):
    name = "stepped_shaft"
    weight = 12
    category = "mechanical"
    tags = ["shaft", "round", "stepped", "constrained"]

    def generate(self):
        n_steps = random.randint(2, 5)
        steps = []
        prev_d = _r(30, 120, 5)
        for _ in range(n_steps):
            d = max(10, prev_d - _r(0, 20, 5))
            l = _r(20, 200, 10)
            steps.append({"diameter": d, "length": l})
            prev_d = d

        has_hole = random.random() < 0.3
        min_d = min(s["diameter"] for s in steps)
        hole_d = _r(5, min_d * 0.6, 2) if has_hole else None

        has_fillet = random.random() < 0.25
        fillet_r = _r(1, 5, 0.5) if has_fillet else None

        step_str = ", ".join(f"{s['diameter']}mm x {s['length']}mm" for s in steps)
        total_l = sum(s["length"] for s in steps)
        max_d = max(s["diameter"] for s in steps)

        prompt = _vary([
            "Create a stepped shaft: {ss}",
            "Shaft with {n} steps: {ss}",
            "Stepped shaft {ss}",
            "Multi-diameter shaft: {ss}",
            "Turned shaft: {ss}",
            "Lathe-turned shaft with sections {ss}",
        ], ss=step_str, n=n_steps)

        if has_hole:
            prompt += f" with through hole {hole_d}mm"
        if has_fillet:
            prompt += f", fillet radius {fillet_r}mm"

        op: Dict[str, Any] = {"type": "create_shaft", "steps": steps}
        if hole_d:
            op["center_hole_diameter"] = hole_d
        if fillet_r:
            op["fillet_radius"] = fillet_r

        desc = f"{n_steps}-step shaft: L={total_l}mm, max D={max_d}mm"
        if hole_d:
            desc += f", bore D{hole_d}mm"
        if fillet_r:
            desc += f", fillet R{fillet_r}mm"

        dsl = {"operations": [op], "units": "mm", "description": desc}

        # Constraints
        constraints = []
        for i in range(len(steps) - 1):
            constraints.append(coaxial(steps[i]["diameter"], steps[i]["length"],
                                       steps[i + 1]["diameter"], steps[i + 1]["length"]))
        if hole_d:
            constraints.append(concentric(hole_d, min_d))

        return prompt, dsl, constraints, _occ_meta_shaft(steps, hole_d)


@register_plugin
class FlangePlugin(GeneratorPlugin):
    name = "flange"
    weight = 8
    category = "mechanical"
    tags = ["round", "bolt_pattern", "constrained"]

    def generate(self):
        od = _r(80, 500, 10)
        id_ = _r(20, od * 0.5, 5)
        t = _r(8, 50, 2)
        n_bolts = random.choice([4, 6, 8, 10, 12])
        bcd = _r(id_ + 20, od - 10, 5)
        bhd = _r(6, 20, 2)

        prompt = _vary([
            "Flange: outer {od}mm, inner {id}mm, {t}mm thick, {n} bolts on PCD {bcd}mm, bolt holes {bhd}mm",
            "Create a flange OD {od} ID {id} thickness {t} with {n} bolt holes D{bhd} on PCD {bcd}",
            "Make a {n}-bolt flange: OD={od}, ID={id}, t={t}, PCD={bcd}, hole D={bhd}",
            "{n}-bolt flange: outer diameter {od}, bore {id}, thick {t}, bolt circle {bcd}, bolt hole {bhd}",
            "Pipe flange: OD{od} ID{id} {t}mm thick {n}x M{bhd} on PCD{bcd}",
        ], od=od, id=id_, t=t, n=n_bolts, bcd=bcd, bhd=bhd)

        dsl = {
            "operations": [{
                "type": "create_flange",
                "outer_diameter": od, "inner_diameter": id_, "thickness": t,
                "bolt_circle_diameter": bcd, "bolt_hole_diameter": bhd, "num_bolts": n_bolts,
            }],
            "units": "mm",
            "description": f"Flange: OD{od}mm, ID{id_}mm, {n_bolts} bolts on PCD{bcd}mm",
        }
        constraints = [
            concentric(id_, od),
            bolt_circle_pattern(bcd, bhd, n_bolts),
        ]
        return prompt, dsl, constraints, OCCMetadata(
            occ_api_calls=[
                f"BRepPrimAPI_MakeCylinder({od / 2}, {t})",
                f"BRepAlgoAPI_Cut (bore D{id_})",
                f"BRepAlgoAPI_Cut (x{n_bolts} bolt holes D{bhd} on PCD{bcd})",
            ],
            estimated_faces=3 + 3 * n_bolts,
            boolean_ops=1 + n_bolts,
            topology_type="solid",
        )


@register_plugin
class GearBlankPlugin(GeneratorPlugin):
    name = "gear_blank"
    weight = 6
    category = "mechanical"
    tags = ["round", "teeth", "constrained"]

    def generate(self):
        od = _r(50, 600, 10)
        bore = _r(10, od * 0.35, 5)
        fw = _r(10, 100, 5)
        teeth = random.randint(8, 80)

        has_hub = random.random() < 0.3
        hub_d = _r(bore + 10, od * 0.6, 5) if has_hub else None
        hub_l = _r(10, fw, 5) if has_hub else None

        prompt = _vary([
            "Gear blank: OD {od}mm, bore {bore}mm, face width {fw}mm, {t} teeth",
            "Gear: outer diameter {od}, bore {bore}, {t} teeth, width {fw}mm",
            "Spur gear blank {od}mm OD {t}T bore {bore}mm face {fw}mm",
            "Create a gear: {t} teeth, OD={od}, bore={bore}, face={fw}",
            "Gear wheel: D{od} B{bore} {t}T W{fw}",
        ], od=od, bore=bore, fw=fw, t=teeth)

        if has_hub:
            prompt += f" with hub D{hub_d}mm x {hub_l}mm"

        op: Dict[str, Any] = {
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore,
            "face_width": fw, "num_teeth": teeth,
        }
        if hub_d:
            op["hub_diameter"] = hub_d
            op["hub_length"] = hub_l

        dsl = {"operations": [op], "units": "mm",
               "description": f"Gear blank: OD{od}mm, {teeth}T, bore D{bore}mm"}

        constraints = [concentric(bore, od)]
        if hub_d:
            constraints.append(concentric(bore, hub_d))
            constraints.append(coaxial(od, fw, hub_d, hub_l))

        return prompt, dsl, constraints, OCCMetadata(
            occ_api_calls=[
                f"BRepPrimAPI_MakeCylinder({od / 2}, {fw}) [disc]",
                f"BRepAlgoAPI_Cut (bore D{bore})",
            ] + ([f"BRepAlgoAPI_Fuse (hub D{hub_d} x {hub_l})"] if hub_d else []),
            estimated_faces=3 + (3 if hub_d else 0),
            boolean_ops=1 + (1 if hub_d else 0),
            topology_type="solid",
        )


@register_plugin
class PipePlugin(GeneratorPlugin):
    name = "pipe"
    weight = 5
    category = "mechanical"
    tags = ["round", "hollow", "constrained"]

    def generate(self):
        od = _r(20, 400, 5)
        wall = _r(2, od * 0.25, 1)
        id_ = od - 2 * wall
        length = _r(50, 2000, 10)
        prompt = _vary([
            "Pipe: outer diameter {od}mm, inner diameter {id}mm, length {l}mm",
            "Tube OD {od} ID {id} length {l}",
            "Hollow tube: OD={od}, ID={id}, L={l}",
            "Pipe outer {od}mm inner {id}mm {l}mm long",
            "Structural tube: {od}mm OD, {wt}mm wall, {l}mm long",
        ], od=od, id=id_, l=length, wt=wall)
        dsl = {
            "operations": [{"type": "create_pipe", "outer_diameter": od,
                            "inner_diameter": id_, "length": length}],
            "units": "mm",
            "description": f"Pipe: OD{od}mm, ID{id_}mm, L{length}mm",
        }
        return prompt, dsl, [concentric(id_, od)], OCCMetadata(
            occ_api_calls=[
                f"BRepPrimAPI_MakeCylinder({od / 2}, {length})",
                f"BRepAlgoAPI_Cut (bore D{id_})",
            ],
            estimated_faces=4, boolean_ops=1, topology_type="solid",
        )


@register_plugin
class WasherPlugin(GeneratorPlugin):
    name = "washer"
    weight = 3
    category = "mechanical"
    tags = ["round", "thin", "constrained"]

    def generate(self):
        od = _r(10, 60, 2)
        id_ = _r(4, od * 0.6, 1)
        t = _r(1, 8, 0.5)
        prompt = _vary([
            "Washer: OD {od}mm, ID {id}mm, thickness {t}mm",
            "Flat washer outer {od} inner {id} thick {t}",
            "Washer OD={od}, ID={id}, t={t}",
            "Plain washer {od}/{id}/{t}",
        ], od=od, id=id_, t=t)
        dsl = {
            "operations": [{"type": "create_washer", "outer_diameter": od,
                            "inner_diameter": id_, "thickness": t}],
            "units": "mm", "description": f"Washer: OD{od}mm, ID{id_}mm, t{t}mm",
        }
        return prompt, dsl, [concentric(id_, od)], OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeCylinder({od / 2}, {t})",
                           f"BRepAlgoAPI_Cut (hole D{id_})"],
            estimated_faces=4, boolean_ops=1, topology_type="solid",
        )


@register_plugin
class LBracketPlugin(GeneratorPlugin):
    name = "l_bracket"
    weight = 3
    category = "mechanical"
    tags = ["structural", "bracket"]

    def generate(self):
        a1 = _r(30, 200, 5)
        a2 = _r(30, 200, 5)
        w = _r(15, 80, 5)
        t = _r(3, 15, 1)
        has_hole = random.random() < 0.4
        hd = _r(4, t * 2, 1) if has_hole else None
        prompt = _vary([
            "L-bracket: arm1 {a1}mm, arm2 {a2}mm, width {w}mm, thickness {t}mm",
            "L bracket {a1}x{a2}mm width {w} thick {t}",
            "Angle bracket: {a1}mm x {a2}mm, w={w}, t={t}",
        ], a1=a1, a2=a2, w=w, t=t)
        if has_hole:
            prompt += f" with hole diameter {hd}mm"
        op: Dict[str, Any] = {"type": "create_l_bracket", "arm1_length": a1,
                               "arm2_length": a2, "width": w, "thickness": t}
        if hd:
            op["hole_diameter"] = hd
        dsl = {"operations": [op], "units": "mm",
               "description": f"L-Bracket: {a1}x{a2}mm, w{w}mm, t{t}mm"}
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=["BRepPrimAPI_MakeBox (arm1)", "BRepPrimAPI_MakeBox (arm2)",
                           "BRepAlgoAPI_Fuse"],
            estimated_faces=10, boolean_ops=1, topology_type="solid",
        )


@register_plugin
class BearingHousingPlugin(GeneratorPlugin):
    name = "bearing_housing"
    weight = 3
    category = "mechanical"
    tags = ["housing", "constrained"]

    def generate(self):
        bore = _r(15, 100, 5)
        ow = _r(bore + 30, bore + 100, 5)
        oh = _r(bore + 20, bore + 80, 5)
        hl = _r(20, 80, 5)
        prompt = _vary([
            "Bearing housing: bore {b}mm, width {w}mm, height {h}mm, length {l}mm",
            "Pillow block bearing: bore {b}, block {w}x{h}x{l}",
            "Plummer block: bore D{b}, housing {w}x{h}x{l}mm",
        ], b=bore, w=ow, h=oh, l=hl)
        dsl = {
            "operations": [{"type": "create_bearing_housing", "bore_diameter": bore,
                            "outer_width": ow, "outer_height": oh, "housing_length": hl}],
            "units": "mm",
            "description": f"Bearing housing: bore D{bore}mm, {ow}x{oh}x{hl}mm",
        }
        return prompt, dsl, [], OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeBox({ow}, {hl}, {oh})",
                           f"BRepAlgoAPI_Cut (bore D{bore})"],
            estimated_faces=7, boolean_ops=1, topology_type="solid",
        )


# ─── Assembly-Level Parts (plate + features) ─────────────────────────────

@register_plugin
class MountingPlatePlugin(GeneratorPlugin):
    """Plate with bosses, through-holes, and mounting holes — full constraint aware."""
    name = "mounting_plate"
    weight = 10
    category = "assembly"
    tags = ["plate", "assembly", "constrained", "multi_feature"]

    def generate(self):
        pl = _r(80, 400, 10)
        pw = _r(60, 300, 10)
        ph = _r(8, 40, 2)
        features = []
        feat_desc = []
        constraints = []

        # Boss
        if random.random() < 0.5:
            bd = _r(20, min(pl, pw) * 0.4, 5)
            bh = _r(10, 80, 5)
            features.append({"feature_type": "boss_cylinder", "diameter": bd,
                             "height": bh, "position": [0, 0, ph]})
            feat_desc.append(f"boss D{bd}x{bh}")

        # Central through hole (concentric with boss if present)
        if random.random() < 0.4:
            hd = _r(5, 30, 2)
            total_h = ph + (features[0]["height"] if features else 0)
            features.append({"feature_type": "hole_through", "diameter": hd,
                             "height": total_h, "position": [0, 0, 0]})
            feat_desc.append(f"center hole D{hd}")
            if features and features[0]["feature_type"] == "boss_cylinder":
                constraints.append(concentric(hd, features[0]["diameter"]))

        # Corner mounting holes with symmetric constraint
        n_holes = random.choice([0, 4, 4, 4, 6])
        if n_holes > 0:
            hd = _r(4, 15, 1)
            offset = _r(10, 30, 5)
            cx = pl / 2 - offset
            cy = pw / 2 - offset
            if n_holes == 4:
                for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
                    features.append({"feature_type": "hole_through", "diameter": hd,
                                     "height": ph, "position": [round(sx * cx, 1),
                                                                 round(sy * cy, 1), 0]})
                constraints.append(symmetric_pair(cx, hd))
                constraints.append(symmetric_pair(cy, hd))
            feat_desc.append(f"{n_holes}x mount holes D{hd}")

        if not features:
            hd = _r(5, 20, 2)
            features.append({"feature_type": "hole_through", "diameter": hd,
                             "height": ph, "position": [0, 0, 0]})
            feat_desc.append(f"center hole D{hd}")

        feat_str = ", ".join(feat_desc)
        prompt = _vary([
            "Plate {l}x{w}mm, {h}mm thick with {f}",
            "Mounting plate {l}x{w}x{h}mm: {f}",
            "Base plate {l} by {w} thickness {h} with {f}",
            "Rectangular plate {l}x{w}x{h} featuring {f}",
            "Create a mounting plate: {l}x{w}mm, {h}mm thick, {f}",
        ], l=pl, w=pw, h=ph, f=feat_str)

        dsl = {
            "operations": [{"type": "create_assembly", "base_type": "box",
                            "base_length": pl, "base_width": pw, "base_height": ph,
                            "features": features}],
            "units": "mm",
            "description": f"Plate {pl}x{pw}x{ph}mm with {feat_str}",
        }
        return prompt, dsl, constraints, _occ_meta_assembly("box", features)


@register_plugin
class CounterborePlatePlugin(GeneratorPlugin):
    """Plate with counterbore holes — advanced assembly feature."""
    name = "counterbore_plate"
    weight = 6
    category = "assembly"
    tags = ["plate", "assembly", "counterbore", "constrained"]

    def generate(self):
        pl = _r(100, 500, 10)
        pw = _r(80, 400, 10)
        ph = _r(15, 50, 5)

        clearance_d = _r(8, 25, 1)
        step_d = _r(clearance_d + 5, clearance_d * 2, 2)
        step_depth = _r(5, ph * 0.5, 2)
        offset = _r(15, 40, 5)

        features = []
        cx = pl / 2 - offset
        cy = pw / 2 - offset

        for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            px, py = round(sx * cx, 1), round(sy * cy, 1)
            features.append({"feature_type": "hole_through", "diameter": clearance_d,
                             "height": ph, "position": [px, py, 0]})
            features.append({"feature_type": "hole_blind", "diameter": step_d,
                             "height": step_depth,
                             "position": [px, py, round(ph - step_depth, 1)]})

        prompt = _vary([
            "Plate {l}x{w}x{h}mm with 4 corner counterbores: clearance D{cd} through, step D{sd} depth {sdp}mm, offset {off}mm from edges",
            "Mounting plate {l}x{w}x{h} with counterbore holes D{cd}/D{sd}x{sdp} at {off}mm offset",
            "Create a {l}x{w}mm plate {h}mm thick with 4 counterbored holes clearance {cd}mm stepped to {sd}mm depth {sdp}mm at {off}mm from corners",
        ], l=pl, w=pw, h=ph, cd=clearance_d, sd=step_d, sdp=step_depth, off=offset)

        dsl = {
            "operations": [{"type": "create_assembly", "base_type": "box",
                            "base_length": pl, "base_width": pw, "base_height": ph,
                            "features": features}],
            "units": "mm",
            "description": f"Plate {pl}x{pw}x{ph}mm with 4 counterbores: D{clearance_d}/D{step_d}x{step_depth}mm",
        }
        constraints = [
            concentric(clearance_d, step_d),
            symmetric_pair(cx, clearance_d),
            symmetric_pair(cy, clearance_d),
        ]
        return prompt, dsl, constraints, _occ_meta_assembly("box", features)


@register_plugin
class MultiBossPlatePlugin(GeneratorPlugin):
    """Plate with multiple bosses and holes — complex assembly."""
    name = "multi_boss_plate"
    weight = 5
    category = "assembly"
    tags = ["plate", "assembly", "multi_feature", "constrained"]

    def generate(self):
        pl = _r(150, 500, 10)
        pw = _r(100, 400, 10)
        ph = _r(10, 30, 5)

        n_bosses = random.randint(1, 3)
        features = []
        feat_desc = []
        constraints = []

        for i in range(n_bosses):
            bd = _r(20, 60, 5)
            bh = _r(15, 60, 5)
            # Spread bosses across the plate
            bx = _r(-pl * 0.3, pl * 0.3, 10)
            by = _r(-pw * 0.3, pw * 0.3, 10)
            features.append({"feature_type": "boss_cylinder", "diameter": bd,
                             "height": bh, "position": [bx, by, ph]})
            # Through hole in each boss
            hole_d = _r(5, bd * 0.5, 2)
            features.append({"feature_type": "hole_through", "diameter": hole_d,
                             "height": ph + bh, "position": [bx, by, 0]})
            feat_desc.append(f"boss D{bd}x{bh} with hole D{hole_d}")
            constraints.append(concentric(hole_d, bd))

        # Mounting holes
        mhd = _r(5, 12, 1)
        off = _r(12, 25, 5)
        cx, cy = pl / 2 - off, pw / 2 - off
        for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            features.append({"feature_type": "hole_through", "diameter": mhd,
                             "height": ph, "position": [round(sx * cx, 1),
                                                        round(sy * cy, 1), 0]})
        feat_desc.append(f"4x mount holes D{mhd}")
        constraints.append(symmetric_pair(cx, mhd))

        feat_str = ", ".join(feat_desc)
        prompt = _vary([
            "Plate {l}x{w}x{h}mm with {f}",
            "Multi-boss mounting plate {l}x{w}x{h}: {f}",
            "Complex plate: {l}x{w}mm {h}mm thick, features: {f}",
        ], l=pl, w=pw, h=ph, f=feat_str)

        dsl = {
            "operations": [{"type": "create_assembly", "base_type": "box",
                            "base_length": pl, "base_width": pw, "base_height": ph,
                            "features": features}],
            "units": "mm",
            "description": f"Plate {pl}x{pw}x{ph}mm: {feat_str}",
        }
        return prompt, dsl, constraints, _occ_meta_assembly("box", features)


@register_plugin
class ManifoldBlockPlugin(GeneratorPlugin):
    """Hydraulic manifold block — box with multiple cross-drilled ports."""
    name = "manifold_block"
    weight = 4
    category = "assembly"
    tags = ["hydraulic", "assembly", "multi_feature"]

    def generate(self):
        l = _r(100, 300, 10)
        w = _r(80, 200, 10)
        h = _r(60, 150, 10)
        n_ports = random.randint(3, 8)
        port_d = _r(10, 30, 2)

        features = []
        for i in range(n_ports):
            px = _r(-l * 0.35, l * 0.35, 10)
            pz = _r(h * 0.2, h * 0.8, 5)
            features.append({"feature_type": "hole_through", "diameter": port_d,
                             "height": w, "position": [px, 0, pz]})

        prompt = _vary([
            "Hydraulic manifold block {l}x{w}x{h}mm with {n} ports D{d}mm",
            "Manifold: {l}x{w}x{h} block, {n}x D{d} through-ports",
            "Create a hydraulic manifold {l}x{w}x{h}mm with {n} cross-drilled D{d}mm ports",
        ], l=l, w=w, h=h, n=n_ports, d=port_d)

        dsl = {
            "operations": [{"type": "create_assembly", "base_type": "box",
                            "base_length": l, "base_width": w, "base_height": h,
                            "features": features}],
            "units": "mm",
            "description": f"Manifold: {l}x{w}x{h}mm, {n_ports}x D{port_d}mm ports",
        }
        return prompt, dsl, [], _occ_meta_assembly("box", features)


# ─── Heavy Equipment Parts ───────────────────────────────────────────────

@register_plugin
class TrackRollerPlugin(GeneratorPlugin):
    name = "track_roller"
    weight = 5
    category = "heavy_equipment"
    tags = ["dozer", "undercarriage", "constrained"]

    def generate(self):
        flange_d = _r(140, 220, 10)
        body_d = _r(100, flange_d - 20, 10)
        body_l = _r(100, 250, 10)
        flange_l = _r(15, 40, 5)
        bore = _r(30, 70, 5)
        machine = _pick("D6", "D7", "D8", "D9", "PC200", "PC300", "ZX200")
        prompt = _vary([
            "Track roller for {m}: flange {fd}mm, body {bd}mm, length {bl}mm, bore {b}mm",
            "{m} track roller: {fd}mm flange, {bd}mm body, bore {b}mm",
            "Create a dozer track roller like {m}",
            "Undercarriage track roller {m}-class: flanges D{fd}, body D{bd}, bore D{b}",
        ], m=machine, fd=flange_d, bd=body_d, bl=body_l, b=bore)
        total_l = body_l + 2 * flange_l
        dsl = {
            "operations": [{"type": "create_shaft", "steps": [
                {"diameter": flange_d, "length": flange_l},
                {"diameter": body_d, "length": body_l},
                {"diameter": flange_d, "length": flange_l},
            ], "center_hole_diameter": bore, "fillet_radius": 3}],
            "units": "mm",
            "description": f"{machine} track roller: D{flange_d}/{body_d}mm, L{total_l}mm, bore D{bore}mm",
        }
        constraints = [
            concentric(bore, body_d),
            coaxial(flange_d, flange_l, body_d, body_l),
            symmetric_pair(body_l / 2 + flange_l / 2, flange_d),
        ]
        steps = [{"diameter": flange_d, "length": flange_l},
                 {"diameter": body_d, "length": body_l},
                 {"diameter": flange_d, "length": flange_l}]
        return prompt, dsl, constraints, _occ_meta_shaft(steps, bore)


@register_plugin
class HydraulicCylinderPlugin(GeneratorPlugin):
    name = "hydraulic_cylinder"
    weight = 5
    category = "heavy_equipment"
    tags = ["hydraulic", "constrained"]

    def generate(self):
        bore_d = _r(80, 250, 10)
        rod_d = _r(40, bore_d * 0.7, 10)
        stroke = _r(400, 3000, 50)
        gland_d = _r(bore_d + 10, bore_d + 60, 10)
        gland_l = _r(40, 100, 10)
        piston_l = _r(30, 80, 10)
        prompt = _vary([
            "Hydraulic cylinder: bore {bd}mm, rod {rd}mm, stroke {s}mm",
            "Create a hydraulic ram bore {bd} rod {rd} stroke {s}",
            "Hydraulic actuator: {bd}mm bore, {rd}mm rod, {s}mm stroke",
            "Hyd cyl B{bd} R{rd} S{s}",
        ], bd=bore_d, rd=rod_d, s=stroke)
        dsl = {
            "operations": [{"type": "create_shaft", "steps": [
                {"diameter": gland_d, "length": gland_l},
                {"diameter": rod_d, "length": stroke},
                {"diameter": bore_d, "length": piston_l},
            ], "fillet_radius": 3}],
            "units": "mm",
            "description": f"Hydraulic cylinder: gland D{gland_d}, rod D{rod_d}x{stroke}mm, piston D{bore_d}",
        }
        constraints = [
            coaxial(gland_d, gland_l, rod_d, stroke),
            clearance_fit(rod_d, bore_d),
        ]
        steps = [{"diameter": gland_d, "length": gland_l},
                 {"diameter": rod_d, "length": stroke},
                 {"diameter": bore_d, "length": piston_l}]
        return prompt, dsl, constraints, _occ_meta_shaft(steps)


@register_plugin
class BucketToothPlugin(GeneratorPlugin):
    name = "bucket_tooth"
    weight = 4
    category = "heavy_equipment"
    tags = ["wear_part", "tapered"]

    def generate(self):
        base_d = _r(70, 130, 10)
        mid_d = _r(50, base_d - 10, 10)
        tip_d = _r(25, mid_d - 10, 5)
        total_l = _r(150, 300, 10)
        l1, l2 = round(total_l * 0.3), round(total_l * 0.4)
        l3 = total_l - l1 - l2
        prompt = _vary([
            "Excavator bucket tooth: base {bd}mm, tip {td}mm, length {tl}mm",
            "Bucket tooth base {bd} tapering to {td} length {tl}",
            "Create a bucket tooth {bd}mm to {td}mm, {tl}mm long",
            "GET tooth: base D{bd}, tip D{td}, L{tl}",
        ], bd=base_d, td=tip_d, tl=total_l)
        dsl = {
            "operations": [{"type": "create_shaft", "steps": [
                {"diameter": base_d, "length": l1},
                {"diameter": mid_d, "length": l2},
                {"diameter": tip_d, "length": l3},
            ], "fillet_radius": 5}],
            "units": "mm",
            "description": f"Bucket tooth: D{base_d} to D{tip_d}, L{total_l}mm",
        }
        steps = [{"diameter": base_d, "length": l1},
                 {"diameter": mid_d, "length": l2},
                 {"diameter": tip_d, "length": l3}]
        return prompt, dsl, [], _occ_meta_shaft(steps)


@register_plugin
class SprocketPlugin(GeneratorPlugin):
    name = "sprocket"
    weight = 4
    category = "heavy_equipment"
    tags = ["teeth", "undercarriage"]

    def generate(self):
        od = _r(400, 900, 50)
        bore = _r(100, 300, 10)
        fw = _r(60, 150, 10)
        teeth = random.randint(8, 16)
        machine = _pick("D6", "D8", "D9", "PC300", "PC400")
        prompt = _vary([
            "{m} sprocket: OD {od}mm, bore {b}mm, {t} teeth, face {fw}mm",
            "Sprocket segment: outer {od}, bore {b}, {t}T, width {fw}",
            "Create a dozer sprocket {od}mm OD {t} teeth bore {b}mm",
        ], m=machine, od=od, b=bore, t=teeth, fw=fw)
        dsl = {
            "operations": [{"type": "create_gear_blank", "outer_diameter": od,
                            "bore_diameter": bore, "face_width": fw, "num_teeth": teeth}],
            "units": "mm",
            "description": f"Sprocket: OD{od}mm, {teeth}T, bore D{bore}mm",
        }
        return prompt, dsl, [concentric(bore, od)], OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeCylinder({od / 2}, {fw})",
                           f"BRepAlgoAPI_Cut (bore D{bore})"],
            estimated_faces=3, boolean_ops=1, topology_type="solid",
        )


@register_plugin
class TrackLinkPlugin(GeneratorPlugin):
    name = "track_link"
    weight = 4
    category = "heavy_equipment"
    tags = ["undercarriage", "assembly", "constrained"]

    def generate(self):
        pitch = _r(150, 250, 10)
        width = _r(80, 150, 10)
        height = _r(50, 100, 10)
        pin_d = _r(30, 60, 5)
        prompt = _vary([
            "Track link {p}mm pitch, {w}mm wide, {h}mm tall, pin bore {d}mm",
            "Track chain link: pitch {p}, width {w}, height {h}",
            "Track link for dozer: {p}mm pitch",
            "Undercarriage link: pitch={p}, width={w}, height={h}, bore={d}",
        ], p=pitch, w=width, h=height, d=pin_d)
        features = [
            {"feature_type": "hole_through", "diameter": pin_d, "height": width,
             "position": [round(pitch * 0.35, 1), 0, round(height / 2, 1)]},
            {"feature_type": "hole_through", "diameter": pin_d, "height": width,
             "position": [round(-pitch * 0.35, 1), 0, round(height / 2, 1)]},
        ]
        dsl = {
            "operations": [{"type": "create_assembly", "base_type": "box",
                            "base_length": pitch, "base_width": width, "base_height": height,
                            "features": features}],
            "units": "mm",
            "description": f"Track link: pitch {pitch}mm, pin D{pin_d}mm",
        }
        constraints = [symmetric_pair(round(pitch * 0.35, 1), pin_d)]
        return prompt, dsl, constraints, _occ_meta_assembly("box", features)


@register_plugin
class CuttingEdgePlugin(GeneratorPlugin):
    name = "cutting_edge"
    weight = 3
    category = "heavy_equipment"
    tags = ["wear_part", "flat"]

    def generate(self):
        length = _r(1000, 3000, 100)
        height = _r(100, 250, 10)
        thickness = _r(15, 40, 5)
        prompt = _vary([
            "Cutting edge {l}mm long, {h}mm tall, {t}mm thick",
            "Blade cutting edge: {l}x{h}x{t}mm",
            "Dozer cutting edge {l}mm",
            "Ground engaging edge: L{l} H{h} T{t}",
        ], l=length, h=height, t=thickness)
        dsl = {
            "operations": [{"type": "create_box", "length": length,
                            "width": height, "height": thickness}],
            "units": "mm", "description": f"Cutting edge: {length}x{height}x{thickness}mm",
        }
        return prompt, dsl, [], _occ_meta_box(length, height, thickness)


@register_plugin
class BushingPlugin(GeneratorPlugin):
    name = "bushing"
    weight = 4
    category = "heavy_equipment"
    tags = ["wear_part", "round", "constrained"]

    def generate(self):
        od = _r(40, 120, 5)
        id_ = _r(20, od - 10, 5)
        length = _r(30, 200, 10)
        prompt = _vary([
            "Bushing: OD {od}mm, ID {id}mm, length {l}mm",
            "Bronze bushing outer {od} inner {id} long {l}",
            "Sleeve bushing OD={od}, ID={id}, L={l}",
            "Hardened bushing: outer diameter {od}, bore {id}, length {l}",
        ], od=od, id=id_, l=length)
        dsl = {
            "operations": [{"type": "create_pipe", "outer_diameter": od,
                            "inner_diameter": id_, "length": length}],
            "units": "mm", "description": f"Bushing: OD{od}mm, ID{id_}mm, L{length}mm",
        }
        return prompt, dsl, [concentric(id_, od), clearance_fit(id_ - 0.1, id_)], OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeCylinder({od / 2}, {length})",
                           f"BRepAlgoAPI_Cut (bore D{id_})"],
            estimated_faces=4, boolean_ops=1, topology_type="solid",
        )


# ─── Constraint-Aware Composite Generators ───────────────────────────────

@register_plugin
class ShaftWithBearingFitPlugin(GeneratorPlugin):
    """Shaft designed with bearing journal diameters (H7/f6 fit)."""
    name = "shaft_bearing_fit"
    weight = 5
    category = "assembly"
    tags = ["shaft", "constrained", "fit", "bearing"]

    def generate(self):
        bearing_bore = random.choice([20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80])
        journal_d = bearing_bore  # Shaft journal = bearing bore (f6 fit)
        shoulder_d = _r(journal_d + 5, journal_d + 30, 5)
        journal_l = _r(15, 40, 5)
        body_l = _r(50, 200, 10)

        steps = [
            {"diameter": shoulder_d, "length": _r(10, 20, 5)},
            {"diameter": journal_d, "length": journal_l},
            {"diameter": shoulder_d, "length": body_l},
            {"diameter": journal_d, "length": journal_l},
            {"diameter": shoulder_d, "length": _r(10, 20, 5)},
        ]

        prompt = _vary([
            "Shaft with D{jd}mm bearing journals, shoulder D{sd}mm, body length {bl}mm",
            "Bearing shaft: journals D{jd}, shoulders D{sd}, span {bl}mm",
            "Create a shaft with bearing seats at D{jd}mm, body D{sd}mm x {bl}mm",
            "Stepped shaft for bearings: journal {jd}mm, shoulder {sd}mm, length {bl}mm",
        ], jd=journal_d, sd=shoulder_d, bl=body_l)

        total_l = sum(s["length"] for s in steps)
        dsl = {
            "operations": [{"type": "create_shaft", "steps": steps, "fillet_radius": 2}],
            "units": "mm",
            "description": f"Bearing shaft: journals D{journal_d}mm, shoulders D{shoulder_d}mm, L{total_l}mm",
        }
        constraints = [
            clearance_fit(journal_d, bearing_bore + 0.02),
            coaxial(shoulder_d, body_l, journal_d, journal_l),
            symmetric_pair(body_l / 2 + journal_l, journal_d),
        ]
        return prompt, dsl, constraints, _occ_meta_shaft(steps)


@register_plugin
class FlangedShaftPlugin(GeneratorPlugin):
    """Shaft with an integrated flange — common in power transmission."""
    name = "flanged_shaft"
    weight = 4
    category = "assembly"
    tags = ["shaft", "flange", "constrained", "power_transmission"]

    def generate(self):
        shaft_d = _r(20, 60, 5)
        flange_d = _r(shaft_d + 30, shaft_d + 100, 10)
        flange_l = _r(8, 25, 2)
        shaft_l = _r(60, 200, 10)

        steps = [
            {"diameter": shaft_d, "length": shaft_l},
            {"diameter": flange_d, "length": flange_l},
            {"diameter": shaft_d, "length": _r(20, 60, 10)},
        ]

        has_bore = random.random() < 0.3
        bore_d = _r(5, shaft_d * 0.5, 2) if has_bore else None

        prompt = _vary([
            "Flanged shaft: D{sd}mm shaft, D{fd}mm flange, shaft length {sl}mm",
            "Shaft with integral flange: shaft D{sd}, flange D{fd}x{fl}mm",
            "Create a flanged shaft D{sd}/{fd}mm, length {sl}mm",
        ], sd=shaft_d, fd=flange_d, fl=flange_l, sl=shaft_l)

        if has_bore:
            prompt += f" with center bore D{bore_d}mm"

        op: Dict[str, Any] = {"type": "create_shaft", "steps": steps}
        if bore_d:
            op["center_hole_diameter"] = bore_d

        total_l = sum(s["length"] for s in steps)
        dsl = {
            "operations": [op], "units": "mm",
            "description": f"Flanged shaft: D{shaft_d}/{flange_d}mm, L{total_l}mm" +
                           (f", bore D{bore_d}mm" if bore_d else ""),
        }
        constraints = [coaxial(shaft_d, shaft_l, flange_d, flange_l)]
        if bore_d:
            constraints.append(concentric(bore_d, shaft_d))

        return prompt, dsl, constraints, _occ_meta_shaft(steps, bore_d)


@register_plugin
class GearOnShaftPlugin(GeneratorPlugin):
    """Gear blank matched to a shaft bore (interference fit)."""
    name = "gear_on_shaft"
    weight = 4
    category = "assembly"
    tags = ["gear", "shaft", "constrained", "fit"]

    def generate(self):
        shaft_d = random.choice([20, 25, 30, 35, 40, 50, 60])
        bore_d = shaft_d  # Interference fit: bore = shaft nominal
        od = _r(bore_d + 30, bore_d + 200, 10)
        fw = _r(10, 80, 5)
        teeth = random.randint(12, 60)

        has_hub = random.random() < 0.4
        hub_d = _r(bore_d + 10, od * 0.5, 5) if has_hub else None
        hub_l = _r(10, fw * 0.8, 5) if has_hub else None

        prompt = _vary([
            "Gear for D{sd}mm shaft: OD {od}mm, {t} teeth, face width {fw}mm",
            "Spur gear bore D{sd} OD {od} {t}T width {fw}",
            "Create gear: fits {sd}mm shaft, outer {od}mm, {t} teeth, face {fw}mm",
        ], sd=shaft_d, od=od, t=teeth, fw=fw)

        if has_hub:
            prompt += f" with hub D{hub_d}x{hub_l}mm"

        op: Dict[str, Any] = {
            "type": "create_gear_blank", "outer_diameter": od,
            "bore_diameter": bore_d, "face_width": fw, "num_teeth": teeth,
        }
        if hub_d:
            op["hub_diameter"] = hub_d
            op["hub_length"] = hub_l

        dsl = {"operations": [op], "units": "mm",
               "description": f"Gear: OD{od}mm, bore D{bore_d}mm (for D{shaft_d} shaft), {teeth}T"}
        constraints = [
            interference_fit(shaft_d + 0.02, bore_d),
            concentric(bore_d, od),
        ]
        return prompt, dsl, constraints, OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeCylinder({od / 2}, {fw})",
                           f"BRepAlgoAPI_Cut (bore D{bore_d})"],
            estimated_faces=3, boolean_ops=1, topology_type="solid",
        )


@register_plugin
class FlangeWithGasketPlugin(GeneratorPlugin):
    """Flange pair with gasket — matched bolt patterns."""
    name = "flange_gasket_assembly"
    weight = 3
    category = "assembly"
    tags = ["flange", "gasket", "constrained", "matched"]

    def generate(self):
        od = _r(100, 400, 10)
        id_ = _r(30, od * 0.4, 5)
        t = _r(10, 30, 2)
        gasket_t = _r(2, 6, 1)
        n_bolts = random.choice([4, 6, 8, 12])
        bcd = _r(id_ + 20, od - 15, 5)
        bhd = _r(8, 18, 2)

        prompt = _vary([
            "Flange assembly: OD {od}, bore {id}, thickness {t}mm, {n} bolts D{bhd} on PCD {bcd}, gasket {gt}mm",
            "Flanged joint: OD={od} ID={id} t={t} with {n}x D{bhd} bolts PCD {bcd}, gasket t={gt}",
            "Create flange pair: OD{od} ID{id} thick {t} {n} bolts, plus D{gt}mm gasket",
        ], od=od, id=id_, t=t, n=n_bolts, bcd=bcd, bhd=bhd, gt=gasket_t)

        # The training output is just one flange (the DSL handles single parts)
        dsl = {
            "operations": [{
                "type": "create_flange", "outer_diameter": od, "inner_diameter": id_,
                "thickness": t, "bolt_circle_diameter": bcd,
                "bolt_hole_diameter": bhd, "num_bolts": n_bolts,
            }],
            "units": "mm",
            "description": f"Flange: OD{od} ID{id_} t{t} {n_bolts}x D{bhd} PCD{bcd} (gasket t{gasket_t}mm)",
        }
        constraints = [
            concentric(id_, od),
            bolt_circle_pattern(bcd, bhd, n_bolts),
            clearance_fit(bhd - 1, bhd),  # Bolt clearance in hole
        ]
        return prompt, dsl, constraints, OCCMetadata(
            occ_api_calls=[f"BRepPrimAPI_MakeCylinder({od / 2}, {t})",
                           f"BRepAlgoAPI_Cut (bore D{id_})",
                           f"BRepAlgoAPI_Cut (x{n_bolts} bolt holes)"],
            estimated_faces=3 + 3 * n_bolts, boolean_ops=1 + n_bolts, topology_type="solid",
        )


# ═══════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════

def _generate_one_sample() -> dict:
    """Generate one training example in OpenAI chat format (backward compatible)."""
    registry = PluginRegistry()
    return registry.generate_one()


def generate_dataset(
    output_path: str,
    count: int = 1200,
    seed: int = 42,
    include_metadata: bool = False,
    categories: Optional[List[str]] = None,
) -> dict:
    """
    Generate a JSONL training dataset for fine-tuning.

    Args:
        output_path: Path to write the .jsonl file
        count: Number of training examples to generate
        seed: Random seed for reproducibility
        include_metadata: If True, include constraint + OCC metadata in output
        categories: If set, only generate from these categories

    Returns:
        dict with stats about the generated dataset
    """
    random.seed(seed)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    registry = PluginRegistry()

    type_counts: Dict[str, int] = {}
    category_counts: Dict[str, int] = {}
    constraint_counts: Dict[str, int] = {}
    total_constraints = 0
    total_occ_ops = 0
    samples = []

    for _ in range(count):
        if categories:
            # Filter to requested categories
            cat = random.choice(categories)
            try:
                sample = registry.generate_by_category(cat)
            except ValueError:
                sample = registry.generate_one()
        else:
            sample = registry.generate_one()

        samples.append(sample)

        # Track stats
        try:
            dsl = json.loads(sample["messages"][2]["content"])
            op_type = dsl["operations"][0]["type"]
            type_counts[op_type] = type_counts.get(op_type, 0) + 1
        except (json.JSONDecodeError, KeyError, IndexError):
            pass

        meta = sample.get("metadata", {})
        cat = meta.get("category", "unknown")
        category_counts[cat] = category_counts.get(cat, 0) + 1

        for c in meta.get("constraints", []):
            cname = c.get("name", "unknown")
            constraint_counts[cname] = constraint_counts.get(cname, 0) + 1
            total_constraints += 1

        total_occ_ops += len(meta.get("occ_hints", {}).get("api_calls", []))

    # Shuffle
    random.shuffle(samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            if include_metadata:
                f.write(json.dumps(sample, ensure_ascii=True) + "\n")
            else:
                # Training format only (messages)
                f.write(json.dumps({"messages": sample["messages"]}, ensure_ascii=True) + "\n")

    return {
        "path": output_path,
        "count": len(samples),
        "type_distribution": dict(sorted(type_counts.items(), key=lambda x: -x[1])),
        "category_distribution": dict(sorted(category_counts.items(), key=lambda x: -x[1])),
        "constraint_stats": {
            "total_constraints": total_constraints,
            "constraint_types": dict(sorted(constraint_counts.items(), key=lambda x: -x[1])),
        },
        "occ_stats": {
            "total_api_calls": total_occ_ops,
            "avg_per_sample": round(total_occ_ops / max(1, len(samples)), 1),
        },
        "plugins_used": len(registry.plugins),
        "file_size_kb": round(os.path.getsize(output_path) / 1024, 1),
    }


def generate_validation_set(output_path: str, count: int = 100, seed: int = 99) -> dict:
    """Generate a smaller validation dataset (different seed = different examples)."""
    return generate_dataset(output_path, count=count, seed=seed)

