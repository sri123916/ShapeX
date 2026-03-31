"""
Geometry Engine — Creates and renders 2D/3D shapes from validated DSL.

Supports:
  - 2D sketches (circle, rectangle, polygon, ellipse, triangle)
  - 3D primitives (cylinder, box, sphere, cone, torus)
  - Modifiers (extrude, revolve)
  - Boolean operations (subtract)
  - Mechanical parts (stepped shaft, flange, gear blank)
  - STL export via numpy-stl
  - High-quality matplotlib rendering (2D + 3D)
"""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


# ═══════════════════════════════════════════════════════════════════════════
# Shape Data Classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ShapeResult:
    """Result of geometry execution."""
    shape_type: str
    description: str
    is_3d: bool = False
    params: Dict[str, Any] = field(default_factory=dict)
    vertices_2d: Optional[np.ndarray] = None
    mesh_3d: Optional[Dict] = None
    # For STL export
    stl_vertices: Optional[np.ndarray] = None
    stl_faces: Optional[np.ndarray] = None


# ═══════════════════════════════════════════════════════════════════════════
# 2D Sketch Generators
# ═══════════════════════════════════════════════════════════════════════════

def _circle_points(radius: float, center: List[float], n: int = 100) -> np.ndarray:
    theta = np.linspace(0, 2 * np.pi, n)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    return np.column_stack([x, y])


def _rectangle_points(width: float, height: float, center: List[float]) -> np.ndarray:
    cx, cy = center
    hw, hh = width / 2, height / 2
    return np.array([
        [cx - hw, cy - hh], [cx + hw, cy - hh],
        [cx + hw, cy + hh], [cx - hw, cy + hh],
        [cx - hw, cy - hh],
    ])


def _polygon_points(sides: int, radius: float, center: List[float]) -> np.ndarray:
    cx, cy = center
    angles = np.linspace(0, 2 * np.pi, sides + 1) + np.pi / 2
    x = cx + radius * np.cos(angles)
    y = cy + radius * np.sin(angles)
    return np.column_stack([x, y])


def _ellipse_points(semi_major: float, semi_minor: float, center: List[float], n: int = 100) -> np.ndarray:
    theta = np.linspace(0, 2 * np.pi, n)
    x = center[0] + semi_major * np.cos(theta)
    y = center[1] + semi_minor * np.sin(theta)
    return np.column_stack([x, y])


def _triangle_points(base: float, height: float, center: List[float]) -> np.ndarray:
    cx, cy = center
    return np.array([
        [cx - base / 2, cy - height / 3], [cx + base / 2, cy - height / 3],
        [cx, cy + 2 * height / 3], [cx - base / 2, cy - height / 3],
    ])


# ═══════════════════════════════════════════════════════════════════════════
# 3D Mesh Generators
# ═══════════════════════════════════════════════════════════════════════════

def _cylinder_mesh(radius: float, height: float, n: int = 40):
    return {
        "type": "cylinder", "radius": radius, "height": height, "n": n,
    }


def _box_mesh(length: float, width: float, height: float):
    l, w, h = length / 2, width / 2, height / 2
    vertices = np.array([
        [-l, -w, -h], [l, -w, -h], [l, w, -h], [-l, w, -h],
        [-l, -w, h], [l, -w, h], [l, w, h], [-l, w, h],
    ])
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [2, 3, 7, 6],
        [0, 3, 7, 4], [1, 2, 6, 5],
    ]
    return {"vertices": vertices, "faces": faces, "type": "box"}


def _sphere_mesh(radius: float, n: int = 30):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones(np.size(u)), np.cos(v))
    return {"x": x, "y": y, "z": z, "type": "sphere", "radius": radius}


def _cone_mesh(base_radius: float, top_radius: float, height: float, n: int = 40):
    theta = np.linspace(0, 2 * np.pi, n)
    z = np.array([0, height])
    r = np.array([base_radius, top_radius])
    theta_grid, z_grid = np.meshgrid(theta, z)
    r_grid = np.interp(z_grid, z, r)
    x = r_grid * np.cos(theta_grid)
    y = r_grid * np.sin(theta_grid)
    return {"x": x, "y": y, "z": z_grid, "type": "cone"}


def _torus_mesh(major_radius: float, minor_radius: float, n: int = 40):
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, 2 * np.pi, n)
    u, v = np.meshgrid(u, v)
    x = (major_radius + minor_radius * np.cos(v)) * np.cos(u)
    y = (major_radius + minor_radius * np.cos(v)) * np.sin(u)
    z = minor_radius * np.sin(v)
    return {"x": x, "y": y, "z": z, "type": "torus"}


def _extruded_mesh(vertices_2d: np.ndarray, height: float):
    n = len(vertices_2d)
    bottom_3d = np.column_stack([vertices_2d, np.zeros(n)])
    top_3d = np.column_stack([vertices_2d, np.full(n, height)])
    return {"bottom": bottom_3d, "top": top_3d, "type": "extruded", "height": height}


# ═══════════════════════════════════════════════════════════════════════════
# Mechanical Part Mesh Generators
# ═══════════════════════════════════════════════════════════════════════════

def _shaft_mesh(steps, center_hole_diameter=None, fillet_radius=None):
    """Generate mesh data for a stepped shaft."""
    return {
        "type": "shaft",
        "steps": steps,
        "center_hole_diameter": center_hole_diameter,
        "fillet_radius": fillet_radius,
    }


def _flange_mesh(outer_d, inner_d, thickness, bolt_circle_d, bolt_hole_d, num_bolts):
    return {
        "type": "flange",
        "outer_diameter": outer_d, "inner_diameter": inner_d,
        "thickness": thickness, "bolt_circle_diameter": bolt_circle_d,
        "bolt_hole_diameter": bolt_hole_d, "num_bolts": num_bolts,
    }


def _gear_blank_mesh(outer_d, bore_d, face_width, num_teeth, hub_d=None, hub_l=None):
    return {
        "type": "gear_blank",
        "outer_diameter": outer_d, "bore_diameter": bore_d,
        "face_width": face_width, "num_teeth": num_teeth,
        "hub_diameter": hub_d, "hub_length": hub_l,
    }


def _assembly_mesh(base_type, base_length, base_width, base_height, base_radius, features):
    """Generate mesh data for an assembly (base body + features)."""
    return {
        "type": "assembly",
        "base_type": base_type,
        "base_length": base_length, "base_width": base_width,
        "base_height": base_height, "base_radius": base_radius,
        "features": features,
    }


# ═══════════════════════════════════════════════════════════════════════════
# STL Generation Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _generate_cylinder_stl(radius: float, height: float, n: int = 40):
    """Generate STL triangles for a cylinder."""
    theta = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    vertices = []
    faces = []

    # Bottom center, top center
    bc = np.array([0, 0, 0])
    tc = np.array([0, 0, height])

    # Bottom ring + top ring
    for i in range(n):
        bv = np.array([radius * np.cos(theta[i]), radius * np.sin(theta[i]), 0])
        tv = np.array([radius * np.cos(theta[i]), radius * np.sin(theta[i]), height])
        vertices.extend([bv, tv])

    v = np.array(vertices)
    tris = []

    for i in range(n):
        ni = (i + 1) % n
        bi, ti = 2 * i, 2 * i + 1
        bni, tni = 2 * ni, 2 * ni + 1

        # Side faces (2 triangles per quad)
        tris.append([v[bi], v[bni], v[ti]])
        tris.append([v[ti], v[bni], v[tni]])

        # Bottom face
        tris.append([bc, v[bni], v[bi]])
        # Top face
        tris.append([tc, v[ti], v[tni]])

    return np.array(tris)


def _generate_box_stl(length: float, width: float, height: float):
    """Generate STL triangles for a box."""
    l, w, h = length / 2, width / 2, height / 2
    v = np.array([
        [-l, -w, -h], [l, -w, -h], [l, w, -h], [-l, w, -h],
        [-l, -w, h], [l, -w, h], [l, w, h], [-l, w, h],
    ])
    # 6 faces x 2 triangles each
    face_quads = [
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [2, 3, 7, 6],
        [0, 3, 7, 4], [1, 2, 6, 5],
    ]
    tris = []
    for q in face_quads:
        tris.append([v[q[0]], v[q[1]], v[q[2]]])
        tris.append([v[q[0]], v[q[2]], v[q[3]]])
    return np.array(tris)


def generate_stl_bytes(shape_result: ShapeResult) -> bytes:
    """Generate binary STL file bytes from a ShapeResult."""
    try:
        from stl import mesh as stl_mesh
    except ImportError:
        raise RuntimeError(
            "numpy-stl is required for STL export. Install it: pip install numpy-stl"
        )

    triangles = _get_triangles(shape_result)

    stl_model = stl_mesh.Mesh(np.zeros(len(triangles), dtype=stl_mesh.Mesh.dtype))
    for i, tri in enumerate(triangles):
        stl_model.vectors[i] = tri

    buf = io.BytesIO()
    stl_model.save("shape.stl", fh=buf)
    buf.seek(0)
    return buf.read()


def _tris_to_buffers(triangles):
    """Convert triangle array to flat vertex + index lists."""
    vertices = []
    indices = []
    for tri in triangles:
        base = len(vertices) // 3
        for pt in tri:
            vertices.extend([float(pt[0]), float(pt[1]), float(pt[2])])
        indices.extend([base, base + 1, base + 2])
    return vertices, indices


# Color palette for components
_COLORS = {
    "body":      "#4a90d9",   # Steel blue — primary body
    "body_alt":  "#5aa0e8",   # Lighter blue — alternate sections
    "hole":      "#e85050",   # Red — holes/bores
    "cbore":     "#ff8844",   # Orange — counterbore step
    "boss":      "#50b860",   # Green — bosses/protrusions
    "inner":     "#d06040",   # Orange-red — inner surfaces
    "teeth":     "#c8a040",   # Gold — gear teeth
    "hub":       "#a07030",   # Bronze — hubs
    "bolt":      "#e85050",   # Red — bolt holes
    "arm1":      "#4a90d9",   # Blue — L-bracket arm 1
    "arm2":      "#6ab0f0",   # Light blue — L-bracket arm 2
    "base":      "#4a80c0",   # Base plates
    "pad":       "#c8a040",   # Gold — pad features
}


def generate_threejs_mesh(shape_result: ShapeResult) -> dict:
    """Generate Three.js-compatible mesh data with separate colored components."""
    p = shape_result.params
    st = shape_result.shape_type
    components = _get_components(st, p)
    return {"components": components}


def _make_component(name: str, triangles, color: str) -> dict:
    """Build a single component dict."""
    verts, idx = _tris_to_buffers(triangles)
    return {"name": name, "vertices": verts, "indices": idx, "color": color}


def _get_components(shape_type: str, p: dict) -> list:
    """Get list of colored components for any shape."""
    st = shape_type

    if st == "cylinder":
        return [_make_component("body", _generate_cylinder_stl(p["radius"], p["height"]), _COLORS["body"])]

    elif st == "box":
        return [_make_component("body", _generate_box_stl(p["length"], p["width"], p["height"]), _COLORS["body"])]

    elif st == "sphere":
        return [_make_component("body", _generate_sphere_stl(p["radius"]), _COLORS["body"])]

    elif st == "cone":
        return [_make_component("body", _generate_cone_stl(p["base_radius"], p.get("top_radius", 0), p["height"]), _COLORS["body"])]

    elif st == "torus":
        return [_make_component("body", _generate_torus_stl(p["major_radius"], p["minor_radius"]), _COLORS["body"])]

    elif st == "shaft":
        comps = []
        z_off = 0
        step_colors = ["#4a90d9", "#5aa0e8", "#6ab0f0", "#7cc0f8", "#8dd0ff"]
        for i, step in enumerate(p.get("steps", [])):
            r, l = step["diameter"] / 2, step["length"]
            t = _generate_cylinder_stl(r, l)
            t[:, :, 2] += z_off
            comps.append(_make_component(f"step_{i+1} (D{step['diameter']}x{step['length']})",
                                          t, step_colors[i % len(step_colors)]))
            z_off += l
        ch = p.get("center_hole_diameter")
        if ch and ch > 0:
            hole = _generate_cylinder_stl(ch / 2, z_off)
            comps.append(_make_component(f"through_hole (D{ch})", hole[:, ::-1, :], _COLORS["hole"]))
        return comps

    elif st == "flange":
        comps = []
        # Outer body
        comps.append(_make_component("outer_body",
            _generate_cylinder_stl(p["outer_diameter"] / 2, p["thickness"]), _COLORS["body"]))
        # Inner bore
        bore = _generate_cylinder_stl(p["inner_diameter"] / 2, p["thickness"])
        comps.append(_make_component(f"bore (D{p['inner_diameter']})", bore[:, ::-1, :], _COLORS["hole"]))
        # Bolt holes
        n_bolts = p.get("num_bolts", 6)
        bcd_r = p.get("bolt_circle_diameter", p["outer_diameter"] * 0.8) / 2
        bhd_r = p.get("bolt_hole_diameter", 12) / 2
        for i in range(n_bolts):
            angle = 2 * np.pi * i / n_bolts
            cx, cy = bcd_r * np.cos(angle), bcd_r * np.sin(angle)
            bh = _generate_cylinder_stl(bhd_r, p["thickness"], n=16)
            bh[:, :, 0] += cx
            bh[:, :, 1] += cy
            comps.append(_make_component(f"bolt_hole_{i+1}", bh[:, ::-1, :], _COLORS["bolt"]))
        return comps

    elif st == "gear_blank":
        comps = []
        comps.append(_make_component("disc",
            _generate_cylinder_stl(p["outer_diameter"] / 2, p["face_width"]), _COLORS["teeth"]))
        bore = _generate_cylinder_stl(p["bore_diameter"] / 2, p["face_width"])
        comps.append(_make_component(f"bore (D{p['bore_diameter']})", bore[:, ::-1, :], _COLORS["hole"]))
        hub_d = p.get("hub_diameter")
        hub_l = p.get("hub_length")
        if hub_d and hub_l:
            hub = _generate_cylinder_stl(hub_d / 2, hub_l)
            hub[:, :, 2] += p["face_width"]
            comps.append(_make_component("hub", hub, _COLORS["hub"]))
        return comps

    elif st == "pipe":
        return [
            _make_component("outer", _generate_cylinder_stl(p["outer_diameter"] / 2, p["length"]), _COLORS["body"]),
            _make_component("inner_bore", _generate_cylinder_stl(p["inner_diameter"] / 2, p["length"])[:, ::-1, :], _COLORS["inner"]),
        ]

    elif st == "washer":
        return [
            _make_component("outer", _generate_cylinder_stl(p["outer_diameter"] / 2, p["thickness"]), _COLORS["teeth"]),
            _make_component("hole", _generate_cylinder_stl(p["inner_diameter"] / 2, p["thickness"])[:, ::-1, :], _COLORS["hole"]),
        ]

    elif st == "l_bracket":
        a1, a2, w, t = p["arm1_length"], p["arm2_length"], p["width"], p["thickness"]
        tris1 = _generate_box_stl(a1, w, t)
        tris1[:, :, 0] += a1 / 2
        tris1[:, :, 2] += t / 2
        tris2 = _generate_box_stl(t, w, a2)
        tris2[:, :, 0] += t / 2
        tris2[:, :, 2] += a2 / 2
        return [
            _make_component("arm_horizontal", tris1, _COLORS["arm1"]),
            _make_component("arm_vertical", tris2, _COLORS["arm2"]),
        ]

    elif st == "bearing_housing":
        comps = []
        base = _generate_box_stl(p["outer_width"], p["housing_length"], p["outer_height"])
        base[:, :, 2] += p["outer_height"] / 2
        comps.append(_make_component("housing_block", base, _COLORS["body"]))
        bore = _generate_cylinder_stl(p["bore_diameter"] / 2, p["housing_length"])
        bore_r = bore.copy()
        bore_r[:, :, 1], bore_r[:, :, 2] = bore[:, :, 2].copy(), bore[:, :, 1].copy()
        bore_r[:, :, 1] -= p["housing_length"] / 2
        bore_r[:, :, 2] += p["outer_height"] / 2
        comps.append(_make_component(f"bore (D{p['bore_diameter']})", bore_r[:, ::-1, :], _COLORS["hole"]))
        return comps

    elif st == "assembly":
        comps = []
        bt = p.get("base_type", "box")
        bh = p.get("base_height", 15)
        if bt == "box":
            bl, bw = p.get("base_length", 200), p.get("base_width", 120)
            base = _generate_box_stl(bl, bw, bh)
            base[:, :, 2] += bh / 2
            comps.append(_make_component(f"base_plate ({bl}x{bw}x{bh})", base, _COLORS["base"]))
        else:
            br = p.get("base_radius", 50)
            comps.append(_make_component("base_disc", _generate_cylinder_stl(br, bh), _COLORS["base"]))
        for fi, f in enumerate(p.get("features", [])):
            ft = f.get("feature_type", "")
            px, py, pz = f.get("position", [0, 0, 0])
            if ft == "boss_cylinder":
                d, h = f.get("diameter", 40), f.get("height", 30)
                boss = _generate_cylinder_stl(d / 2, h)
                boss[:, :, 0] += px; boss[:, :, 1] += py; boss[:, :, 2] += pz
                comps.append(_make_component(f"boss (D{d}x{h})", boss, _COLORS["boss"]))
            elif ft in ("hole_through", "hole_blind"):
                d, h = f.get("diameter", 10), f.get("height", bh)
                hole = _generate_cylinder_stl(d / 2, h, n=20)
                hole[:, :, 0] += px; hole[:, :, 1] += py; hole[:, :, 2] += pz
                is_cbore = ft == "hole_blind"
                label = f"counterbore (D{d}x{h})" if is_cbore else f"hole (D{d})"
                color = _COLORS["cbore"] if is_cbore else _COLORS["hole"]
                comps.append(_make_component(label, hole[:, ::-1, :], color))
            elif ft == "pad_box":
                pl = f.get("length", 20); pw = f.get("width", 20); ph = f.get("height", 10)
                pad = _generate_box_stl(pl, pw, ph)
                pad[:, :, 0] += px; pad[:, :, 1] += py; pad[:, :, 2] += pz + ph / 2
                comps.append(_make_component("pad", pad, _COLORS["pad"]))
        return comps

    else:
        # Fallback: single body
        triangles = _get_triangles_simple(st, p)
        return [_make_component("body", triangles, _COLORS["body"])]


def _get_triangles_simple(st, p):
    """Simple fallback triangle generator."""
    if st == "cylinder":
        return _generate_cylinder_stl(p.get("radius", 20), p.get("height", 50))
    elif st == "box":
        return _generate_box_stl(p.get("length", 20), p.get("width", 20), p.get("height", 20))
    return _generate_box_stl(20, 20, 2)


def _generate_sphere_stl(radius: float, n_lat: int = 20, n_lon: int = 20):
    """Generate STL triangles for a sphere."""
    tris = []
    for i in range(n_lat):
        theta1 = np.pi * i / n_lat
        theta2 = np.pi * (i + 1) / n_lat
        for j in range(n_lon):
            phi1 = 2 * np.pi * j / n_lon
            phi2 = 2 * np.pi * (j + 1) / n_lon
            p1 = np.array([radius * np.sin(theta1) * np.cos(phi1), radius * np.sin(theta1) * np.sin(phi1), radius * np.cos(theta1)])
            p2 = np.array([radius * np.sin(theta2) * np.cos(phi1), radius * np.sin(theta2) * np.sin(phi1), radius * np.cos(theta2)])
            p3 = np.array([radius * np.sin(theta2) * np.cos(phi2), radius * np.sin(theta2) * np.sin(phi2), radius * np.cos(theta2)])
            p4 = np.array([radius * np.sin(theta1) * np.cos(phi2), radius * np.sin(theta1) * np.sin(phi2), radius * np.cos(theta1)])
            tris.append([p1, p2, p3])
            tris.append([p1, p3, p4])
    return np.array(tris)


def _generate_cone_stl(base_radius: float, top_radius: float, height: float, n: int = 40):
    """Generate STL triangles for a cone/frustum."""
    theta = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    bc = np.array([0, 0, 0])
    tc = np.array([0, 0, height])
    tris = []
    for i in range(n):
        ni = (i + 1) % n
        b1 = np.array([base_radius * np.cos(theta[i]), base_radius * np.sin(theta[i]), 0])
        b2 = np.array([base_radius * np.cos(theta[ni]), base_radius * np.sin(theta[ni]), 0])
        t1 = np.array([top_radius * np.cos(theta[i]), top_radius * np.sin(theta[i]), height])
        t2 = np.array([top_radius * np.cos(theta[ni]), top_radius * np.sin(theta[ni]), height])
        tris.append([b1, b2, t1])
        tris.append([t1, b2, t2])
        tris.append([bc, b2, b1])
        if top_radius > 0:
            tris.append([tc, t1, t2])
    return np.array(tris)


def _generate_torus_stl(major_r: float, minor_r: float, n_major: int = 30, n_minor: int = 16):
    """Generate STL triangles for a torus."""
    tris = []
    for i in range(n_major):
        theta1 = 2 * np.pi * i / n_major
        theta2 = 2 * np.pi * (i + 1) / n_major
        for j in range(n_minor):
            phi1 = 2 * np.pi * j / n_minor
            phi2 = 2 * np.pi * (j + 1) / n_minor

            def pt(t, p):
                return np.array([(major_r + minor_r * np.cos(p)) * np.cos(t),
                                 (major_r + minor_r * np.cos(p)) * np.sin(t),
                                 minor_r * np.sin(p)])
            p1, p2, p3, p4 = pt(theta1, phi1), pt(theta2, phi1), pt(theta2, phi2), pt(theta1, phi2)
            tris.append([p1, p2, p3])
            tris.append([p1, p3, p4])
    return np.array(tris)


def _generate_pipe_stl(outer_r: float, inner_r: float, length: float, n: int = 40):
    """Generate STL triangles for a hollow pipe."""
    tris_outer = _generate_cylinder_stl(outer_r, length, n)
    tris_inner = _generate_cylinder_stl(inner_r, length, n)
    # Flip inner normals (reverse winding)
    tris_inner_flipped = tris_inner[:, ::-1, :]
    return np.concatenate([tris_outer, tris_inner_flipped], axis=0)


def _generate_washer_stl(outer_r: float, inner_r: float, thickness: float, n: int = 40):
    """Generate STL triangles for a washer/annular disc."""
    return _generate_pipe_stl(outer_r, inner_r, thickness, n)


def _generate_l_bracket_stl(a1: float, a2: float, w: float, t: float):
    """Generate STL triangles for an L-bracket as two boxes."""
    # Arm1: horizontal box at origin
    tris1 = _generate_box_stl(a1, w, t)
    tris1[:, :, 0] += a1 / 2  # shift so origin is at corner
    tris1[:, :, 2] += t / 2
    # Arm2: vertical box from origin going up
    tris2 = _generate_box_stl(t, w, a2)
    tris2[:, :, 0] += t / 2
    tris2[:, :, 2] += a2 / 2
    return np.concatenate([tris1, tris2], axis=0)


def _generate_flange_stl(outer_d, inner_d, thickness, n=40):
    """Generate STL for flange (outer cylinder minus inner)."""
    return _generate_pipe_stl(outer_d / 2, inner_d / 2, thickness, n)


def _generate_assembly_stl(params):
    """Generate STL for an assembly = base + features."""
    all_tris = []
    bt = params.get("base_type", "box")
    bh = params.get("base_height", 15)
    if bt == "box":
        bl, bw = params.get("base_length", 200), params.get("base_width", 120)
        base = _generate_box_stl(bl, bw, bh)
        base[:, :, 2] += bh / 2  # sit on z=0
        all_tris.append(base)
    else:
        br = params.get("base_radius", 50)
        base = _generate_cylinder_stl(br, bh)
        all_tris.append(base)
    for f in params.get("features", []):
        ft = f.get("feature_type", "")
        px, py, pz = f.get("position", [0, 0, 0])
        if ft == "boss_cylinder":
            d, h = f.get("diameter", 40), f.get("height", 30)
            boss = _generate_cylinder_stl(d / 2, h)
            boss[:, :, 0] += px
            boss[:, :, 1] += py
            boss[:, :, 2] += pz
            all_tris.append(boss)
        elif ft in ("hole_through", "hole_blind"):
            d, h = f.get("diameter", 10), f.get("height", bh)
            hole = _generate_cylinder_stl(d / 2, h)
            hole[:, :, 0] += px
            hole[:, :, 1] += py
            hole[:, :, 2] += pz
            all_tris.append(hole[:, ::-1, :])  # reversed for subtraction visual
    if all_tris:
        return np.concatenate(all_tris, axis=0)
    return _generate_box_stl(10, 10, 10)


def _get_triangles(shape_result: ShapeResult):
    """Get triangle array for any shape type."""
    p = shape_result.params
    st = shape_result.shape_type

    if st == "cylinder":
        return _generate_cylinder_stl(p["radius"], p["height"])
    elif st == "box":
        return _generate_box_stl(p["length"], p["width"], p["height"])
    elif st == "sphere":
        return _generate_sphere_stl(p["radius"])
    elif st == "cone":
        return _generate_cone_stl(p["base_radius"], p.get("top_radius", 0), p["height"])
    elif st == "torus":
        return _generate_torus_stl(p["major_radius"], p["minor_radius"])
    elif st == "shaft":
        all_tris = []
        z_off = 0
        for step in p.get("steps", []):
            r, l = step["diameter"] / 2, step["length"]
            t = _generate_cylinder_stl(r, l)
            t[:, :, 2] += z_off
            all_tris.append(t)
            z_off += l
        ch = p.get("center_hole_diameter")
        if ch and ch > 0:
            hole = _generate_cylinder_stl(ch / 2, z_off)
            all_tris.append(hole[:, ::-1, :])
        return np.concatenate(all_tris) if all_tris else _generate_box_stl(10, 10, 10)
    elif st == "flange":
        return _generate_flange_stl(p["outer_diameter"], p["inner_diameter"], p["thickness"])
    elif st == "gear_blank":
        return _generate_flange_stl(p["outer_diameter"], p["bore_diameter"], p["face_width"])
    elif st == "pipe":
        return _generate_pipe_stl(p["outer_diameter"] / 2, p["inner_diameter"] / 2, p["length"])
    elif st == "washer":
        return _generate_washer_stl(p["outer_diameter"] / 2, p["inner_diameter"] / 2, p["thickness"])
    elif st == "l_bracket":
        return _generate_l_bracket_stl(p["arm1_length"], p["arm2_length"], p["width"], p["thickness"])
    elif st == "bearing_housing":
        base = _generate_box_stl(p["outer_width"], p["housing_length"], p["outer_height"])
        base[:, :, 2] += p["outer_height"] / 2
        bore = _generate_cylinder_stl(p["bore_diameter"] / 2, p["housing_length"])
        # rotate bore to Y-axis: swap y,z
        bore_rotated = bore.copy()
        bore_rotated[:, :, 1], bore_rotated[:, :, 2] = bore[:, :, 2].copy(), bore[:, :, 1].copy()
        bore_rotated[:, :, 1] -= p["housing_length"] / 2
        bore_rotated[:, :, 2] += p["outer_height"] / 2
        return np.concatenate([base, bore_rotated[:, ::-1, :]])
    elif st == "assembly":
        return _generate_assembly_stl(p)
    else:
        # Fallback for extruded / 2D shapes → flat box
        return _generate_box_stl(20, 20, 2)


# ═══════════════════════════════════════════════════════════════════════════
# DSL Executor
# ═══════════════════════════════════════════════════════════════════════════

def execute_dsl(script) -> ShapeResult:
    """Execute a validated CADScript and produce a ShapeResult."""
    current_2d = None
    result = None

    for op in script.operations:
        op_type = op.type

        # ─── 2D Sketches ──────────────────────────────────────────
        if op_type == "sketch_circle":
            current_2d = _circle_points(op.radius, op.center)
            result = ShapeResult(
                shape_type="circle",
                description=f"Circle: radius={op.radius}mm",
                params={"radius": op.radius, "center": op.center},
                vertices_2d=current_2d,
            )

        elif op_type == "sketch_rectangle":
            current_2d = _rectangle_points(op.width, op.height, op.center)
            result = ShapeResult(
                shape_type="rectangle",
                description=f"Rectangle: {op.width}x{op.height}mm",
                params={"width": op.width, "height": op.height, "center": op.center},
                vertices_2d=current_2d,
            )

        elif op_type == "sketch_polygon":
            current_2d = _polygon_points(op.sides, op.radius, op.center)
            result = ShapeResult(
                shape_type="polygon",
                description=f"Polygon: {op.sides} sides, radius={op.radius}mm",
                params={"sides": op.sides, "radius": op.radius, "center": op.center},
                vertices_2d=current_2d,
            )

        elif op_type == "sketch_ellipse":
            current_2d = _ellipse_points(op.semi_major, op.semi_minor, op.center)
            result = ShapeResult(
                shape_type="ellipse",
                description=f"Ellipse: {op.semi_major}x{op.semi_minor}mm",
                params={"semi_major": op.semi_major, "semi_minor": op.semi_minor, "center": op.center},
                vertices_2d=current_2d,
            )

        elif op_type == "sketch_triangle":
            current_2d = _triangle_points(op.base, op.height, op.center)
            result = ShapeResult(
                shape_type="triangle",
                description=f"Triangle: base={op.base}mm, height={op.height}mm",
                params={"base": op.base, "height": op.height, "center": op.center},
                vertices_2d=current_2d,
            )

        # ─── 3D Primitives ────────────────────────────────────────
        elif op_type == "create_cylinder":
            result = ShapeResult(
                shape_type="cylinder",
                description=f"Cylinder: radius={op.radius}mm, height={op.height}mm",
                is_3d=True,
                params={"radius": op.radius, "height": op.height},
                mesh_3d=_cylinder_mesh(op.radius, op.height),
            )

        elif op_type == "create_box":
            result = ShapeResult(
                shape_type="box",
                description=f"Box: {op.length}x{op.width}x{op.height}mm",
                is_3d=True,
                params={"length": op.length, "width": op.width, "height": op.height},
                mesh_3d=_box_mesh(op.length, op.width, op.height),
            )

        elif op_type == "create_sphere":
            result = ShapeResult(
                shape_type="sphere",
                description=f"Sphere: radius={op.radius}mm",
                is_3d=True,
                params={"radius": op.radius},
                mesh_3d=_sphere_mesh(op.radius),
            )

        elif op_type == "create_cone":
            result = ShapeResult(
                shape_type="cone",
                description=f"Cone: base_r={op.base_radius}mm, top_r={op.top_radius}mm, h={op.height}mm",
                is_3d=True,
                params={"base_radius": op.base_radius, "top_radius": op.top_radius, "height": op.height},
                mesh_3d=_cone_mesh(op.base_radius, op.top_radius, op.height),
            )

        elif op_type == "create_torus":
            result = ShapeResult(
                shape_type="torus",
                description=f"Torus: R={op.major_radius}mm, r={op.minor_radius}mm",
                is_3d=True,
                params={"major_radius": op.major_radius, "minor_radius": op.minor_radius},
                mesh_3d=_torus_mesh(op.major_radius, op.minor_radius),
            )

        # ─── Modifiers ────────────────────────────────────────────
        elif op_type == "extrude":
            if current_2d is not None:
                mesh = _extruded_mesh(current_2d, op.height)
                result = ShapeResult(
                    shape_type="extruded_" + (result.shape_type if result else "profile"),
                    description=(result.description if result else "Profile") + f" → extruded {op.height}mm",
                    is_3d=True,
                    params={**(result.params if result else {}), "extrude_height": op.height},
                    mesh_3d=mesh,
                )
                current_2d = None

        elif op_type == "revolve":
            if current_2d is not None:
                result = ShapeResult(
                    shape_type="revolved_" + (result.shape_type if result else "profile"),
                    description=(result.description if result else "Profile") + f" → revolved {op.angle}°",
                    is_3d=True,
                    params={**(result.params if result else {}), "revolve_angle": op.angle, "revolve_axis": op.axis},
                    mesh_3d=_sphere_mesh(result.params.get("radius", 20)) if result else None,
                )
                current_2d = None

        # ─── Boolean Operations ───────────────────────────────────
        elif op_type == "boolean_subtract":
            if result and result.is_3d:
                if result.mesh_3d is None:
                    result.mesh_3d = {}
                if "subtractions" not in result.mesh_3d:
                    result.mesh_3d["subtractions"] = []
                # For shafts, compute total height for the hole
                total_h = op.height
                if total_h is None and result.shape_type == "shaft":
                    total_h = sum(s["length"] for s in result.params.get("steps", []))
                result.mesh_3d["subtractions"].append({
                    "tool_type": op.tool_type,
                    "radius": op.radius,
                    "height": total_h,
                    "length": op.length,
                    "width": op.width,
                    "offset": op.offset,
                })
                result.description += f" (with {op.tool_type} hole)"

        elif op_type == "fillet":
            if result and result.is_3d:
                # Store fillet info in mesh for rendering
                if result.mesh_3d is None:
                    result.mesh_3d = {}
                result.mesh_3d["fillet_radius"] = op.radius
                result.params["fillet_radius"] = op.radius
                result.description += f", fillet R{op.radius}mm"

        elif op_type == "chamfer":
            if result and result.is_3d:
                if result.mesh_3d is None:
                    result.mesh_3d = {}
                result.mesh_3d["chamfer_distance"] = op.distance
                result.params["chamfer_distance"] = op.distance
                result.description += f", chamfer {op.distance}mm"

        # ─── Mechanical Parts ─────────────────────────────────────
        elif op_type == "create_shaft":
            steps_data = [{"diameter": s.diameter, "length": s.length} for s in op.steps]
            total_len = sum(s.length for s in op.steps)
            max_dia = max(s.diameter for s in op.steps)
            fillet_r = getattr(op, 'fillet_radius', None)
            hole_d = op.center_hole_diameter
            desc = f"Stepped shaft: {len(op.steps)} steps, L={total_len}mm, max D={max_dia}mm"
            if hole_d:
                desc += f", through hole D{hole_d}mm"
            if fillet_r:
                desc += f", fillets R{fillet_r}mm"
            result = ShapeResult(
                shape_type="shaft",
                description=desc,
                is_3d=True,
                params={
                    "steps": steps_data,
                    "center_hole_diameter": hole_d,
                    "fillet_radius": fillet_r,
                },
                mesh_3d=_shaft_mesh(steps_data, hole_d, fillet_r),
            )

        elif op_type == "create_flange":
            result = ShapeResult(
                shape_type="flange",
                description=f"Flange: OD={op.outer_diameter}mm, ID={op.inner_diameter}mm, {op.num_bolts} bolts",
                is_3d=True,
                params={
                    "outer_diameter": op.outer_diameter, "inner_diameter": op.inner_diameter,
                    "thickness": op.thickness, "bolt_circle_diameter": op.bolt_circle_diameter,
                    "bolt_hole_diameter": op.bolt_hole_diameter, "num_bolts": op.num_bolts,
                },
                mesh_3d=_flange_mesh(
                    op.outer_diameter, op.inner_diameter, op.thickness,
                    op.bolt_circle_diameter, op.bolt_hole_diameter, op.num_bolts,
                ),
            )

        elif op_type == "create_gear_blank":
            result = ShapeResult(
                shape_type="gear_blank",
                description=f"Gear blank: OD={op.outer_diameter}mm, {op.num_teeth}T, bore={op.bore_diameter}mm",
                is_3d=True,
                params={
                    "outer_diameter": op.outer_diameter, "bore_diameter": op.bore_diameter,
                    "face_width": op.face_width, "num_teeth": op.num_teeth,
                    "hub_diameter": op.hub_diameter, "hub_length": op.hub_length,
                },
                mesh_3d=_gear_blank_mesh(
                    op.outer_diameter, op.bore_diameter, op.face_width,
                    op.num_teeth, op.hub_diameter, op.hub_length,
                ),
            )

        elif op_type == "create_assembly":
            features_data = [
                {
                    "feature_type": f.feature_type,
                    "diameter": f.diameter, "height": f.height,
                    "length": f.length, "width": f.width,
                    "position": f.position,
                }
                for f in op.features
            ]
            n_bosses = sum(1 for f in op.features if "boss" in f.feature_type)
            n_holes = sum(1 for f in op.features if "hole" in f.feature_type)
            base_desc = (f"{op.base_length}x{op.base_width}x{op.base_height}mm plate"
                         if op.base_type == "box"
                         else f"D{op.base_radius * 2}x{op.base_height}mm disc")
            desc = f"Assembly: {base_desc}"
            if n_bosses:
                desc += f", {n_bosses} boss(es)"
            if n_holes:
                desc += f", {n_holes} hole(s)"
            result = ShapeResult(
                shape_type="assembly",
                description=desc,
                is_3d=True,
                params={
                    "base_type": op.base_type,
                    "base_length": op.base_length, "base_width": op.base_width,
                    "base_height": op.base_height, "base_radius": op.base_radius,
                    "features": features_data,
                },
                mesh_3d=_assembly_mesh(
                    op.base_type, op.base_length, op.base_width,
                    op.base_height, op.base_radius, features_data,
                ),
            )

        # ─── Automotive / Additional Mechanical ───────────────────
        elif op_type == "create_pipe":
            result = ShapeResult(
                shape_type="pipe",
                description=f"Pipe: OD={op.outer_diameter}mm, ID={op.inner_diameter}mm, L={op.length}mm",
                is_3d=True,
                params={"outer_diameter": op.outer_diameter, "inner_diameter": op.inner_diameter, "length": op.length},
                mesh_3d={"type": "pipe", "outer_diameter": op.outer_diameter,
                         "inner_diameter": op.inner_diameter, "length": op.length},
            )

        elif op_type == "create_l_bracket":
            result = ShapeResult(
                shape_type="l_bracket",
                description=f"L-Bracket: {op.arm1_length}x{op.arm2_length}mm, w={op.width}mm, t={op.thickness}mm",
                is_3d=True,
                params={"arm1_length": op.arm1_length, "arm2_length": op.arm2_length,
                        "width": op.width, "thickness": op.thickness, "hole_diameter": op.hole_diameter},
                mesh_3d={"type": "l_bracket", "arm1_length": op.arm1_length, "arm2_length": op.arm2_length,
                         "width": op.width, "thickness": op.thickness, "hole_diameter": op.hole_diameter},
            )

        elif op_type == "create_washer":
            result = ShapeResult(
                shape_type="washer",
                description=f"Washer: OD={op.outer_diameter}mm, ID={op.inner_diameter}mm, t={op.thickness}mm",
                is_3d=True,
                params={"outer_diameter": op.outer_diameter, "inner_diameter": op.inner_diameter, "thickness": op.thickness},
                mesh_3d={"type": "washer", "outer_diameter": op.outer_diameter,
                         "inner_diameter": op.inner_diameter, "thickness": op.thickness},
            )

        elif op_type == "create_bearing_housing":
            result = ShapeResult(
                shape_type="bearing_housing",
                description=f"Bearing Housing: bore={op.bore_diameter}mm, {op.outer_width}x{op.outer_height}x{op.housing_length}mm",
                is_3d=True,
                params={"bore_diameter": op.bore_diameter, "outer_width": op.outer_width,
                        "outer_height": op.outer_height, "housing_length": op.housing_length,
                        "bolt_hole_diameter": op.bolt_hole_diameter, "bolt_spacing": op.bolt_spacing},
                mesh_3d={"type": "bearing_housing", "bore_diameter": op.bore_diameter,
                         "outer_width": op.outer_width, "outer_height": op.outer_height,
                         "housing_length": op.housing_length, "bolt_hole_diameter": op.bolt_hole_diameter,
                         "bolt_spacing": op.bolt_spacing},
            )

    if result is None:
        raise ValueError("No geometry produced from DSL operations")

    return result


# ═══════════════════════════════════════════════════════════════════════════
# Renderers
# ═══════════════════════════════════════════════════════════════════════════

def render_shape(shape_result: ShapeResult, dpi: int = 150) -> bytes:
    """Render a ShapeResult to PNG bytes."""
    if shape_result.is_3d:
        return _render_3d(shape_result, dpi)
    else:
        return _render_2d(shape_result, dpi)


def _render_2d(shape: ShapeResult, dpi: int = 150) -> bytes:
    fig, ax = plt.subplots(1, 1, figsize=(6, 6), dpi=dpi)

    pts = shape.vertices_2d
    if pts is not None:
        ax.plot(pts[:, 0], pts[:, 1], 'b-', linewidth=2)
        ax.fill(pts[:, 0], pts[:, 1], alpha=0.15, color='steelblue')

        # Dimensions annotation
        if shape.shape_type == "circle":
            r = shape.params.get("radius", 0)
            c = shape.params.get("center", [0, 0])
            ax.annotate(f'R={r}', xy=(c[0] + r * 0.7, c[1] + r * 0.7),
                        fontsize=10, color='red', fontweight='bold')
        elif shape.shape_type == "rectangle":
            w = shape.params.get("width", 0)
            h = shape.params.get("height", 0)
            c = shape.params.get("center", [0, 0])
            ax.annotate(f'{w}', xy=(c[0], c[1] - h / 2 - h * 0.1),
                        fontsize=9, color='red', ha='center')
            ax.annotate(f'{h}', xy=(c[0] + w / 2 + w * 0.05, c[1]),
                        fontsize=9, color='red', va='center')

    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(shape.description, fontsize=12, fontweight='bold')
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")

    if pts is not None and isinstance(pts, np.ndarray):
        margin = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) * 0.25
        ax.set_xlim(float(pts[:, 0].min()) - margin, float(pts[:, 0].max()) + margin)
        ax.set_ylim(float(pts[:, 1].min()) - margin, float(pts[:, 1].max()) + margin)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _render_3d(shape: ShapeResult, dpi: int = 150) -> bytes:
    fig = plt.figure(figsize=(9, 7), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')

    mesh = shape.mesh_3d
    if mesh is None:
        raise ValueError("No 3D mesh data to render")

    mesh_type = mesh.get("type", "")

    if mesh_type == "cylinder":
        _draw_cylinder(ax, mesh)
    elif mesh_type == "box":
        _draw_box(ax, mesh)
    elif mesh_type == "sphere":
        _draw_surface(ax, mesh, color='steelblue')
    elif mesh_type == "cone":
        _draw_surface(ax, mesh, color='coral')
    elif mesh_type == "torus":
        _draw_surface(ax, mesh, color='mediumpurple')
    elif mesh_type == "extruded":
        _draw_extruded(ax, mesh)
    elif mesh_type == "shaft":
        _draw_shaft(ax, mesh)
    elif mesh_type == "flange":
        _draw_flange(ax, mesh)
    elif mesh_type == "gear_blank":
        _draw_gear_blank(ax, mesh)
    elif mesh_type == "assembly":
        _draw_assembly(ax, mesh)
    elif mesh_type == "pipe":
        _draw_pipe(ax, mesh)
    elif mesh_type == "l_bracket":
        _draw_l_bracket(ax, mesh)
    elif mesh_type == "washer":
        _draw_washer(ax, mesh)
    elif mesh_type == "bearing_housing":
        _draw_bearing_housing(ax, mesh)

    # Draw boolean subtractions as wireframe indicators
    subtractions = mesh.get("subtractions", [])
    for sub in subtractions:
        _draw_subtraction_indicator(ax, sub, mesh)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(shape.description, fontsize=11, fontweight='bold')
    _set_3d_equal_aspect(ax)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ═══════════════════════════════════════════════════════════════════════════
# 3D Drawing Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _draw_cylinder(ax, mesh):
    n = mesh.get("n", 40)
    r = mesh["radius"]
    h = mesh["height"]
    theta = np.linspace(0, 2 * np.pi, n)

    z = np.linspace(0, h, 20)
    theta_grid, z_grid = np.meshgrid(theta, z)
    x_grid = r * np.cos(theta_grid)
    y_grid = r * np.sin(theta_grid)
    ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.4, color='steelblue')

    # Caps
    r_range = np.linspace(0, r, 8)
    for ri in r_range:
        ax.plot(ri * np.cos(theta), ri * np.sin(theta), np.zeros(n), color='steelblue', alpha=0.15)
        ax.plot(ri * np.cos(theta), ri * np.sin(theta), np.full(n, h), color='steelblue', alpha=0.15)


def _draw_box(ax, mesh):
    vertices = mesh["vertices"]
    faces_idx = mesh["faces"]
    faces = [[vertices[i] for i in face] for face in faces_idx]
    poly = Poly3DCollection(faces, alpha=0.3, facecolor='steelblue', edgecolor='navy', linewidth=1)
    ax.add_collection3d(poly)
    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], alpha=0)


def _draw_surface(ax, mesh, color='steelblue'):
    ax.plot_surface(mesh["x"], mesh["y"], mesh["z"], alpha=0.5, color=color, edgecolor='none')


def _draw_extruded(ax, mesh):
    bottom = mesh["bottom"]
    top = mesh["top"]
    ax.plot(bottom[:, 0], bottom[:, 1], bottom[:, 2], 'b-', linewidth=2)
    ax.plot(top[:, 0], top[:, 1], top[:, 2], 'b-', linewidth=2)
    for i in range(0, len(bottom), max(1, len(bottom) // 20)):
        ax.plot([bottom[i, 0], top[i, 0]], [bottom[i, 1], top[i, 1]],
                [bottom[i, 2], top[i, 2]], 'b-', alpha=0.3)
    verts_bottom = [list(zip(bottom[:, 0], bottom[:, 1], bottom[:, 2]))]
    verts_top = [list(zip(top[:, 0], top[:, 1], top[:, 2]))]
    ax.add_collection3d(Poly3DCollection(verts_bottom, alpha=0.2, facecolor='steelblue'))
    ax.add_collection3d(Poly3DCollection(verts_top, alpha=0.2, facecolor='steelblue'))


def _draw_shaft(ax, mesh):
    """Draw a stepped shaft with fillets and through-hole."""
    steps = mesh["steps"]
    center_hole = mesh.get("center_hole_diameter") or mesh.get("fillet_radius") and None
    center_hole = mesh.get("center_hole_diameter")
    fillet_r = mesh.get("fillet_radius")
    n = 60
    theta = np.linspace(0, 2 * np.pi, n)
    z_offset = 0.0
    total_length = sum(s["length"] for s in steps)

    colors = ['#4a90d9', '#5a9fe0', '#6bb0e8', '#7cc0f0', '#8dd0f8']

    for idx, step in enumerate(steps):
        r = step["diameter"] / 2
        length = step["length"]
        color = colors[idx % len(colors)]

        # Cylinder surface
        z = np.linspace(z_offset, z_offset + length, 15)
        theta_grid, z_grid = np.meshgrid(theta, z)
        x_grid = r * np.cos(theta_grid)
        y_grid = r * np.sin(theta_grid)
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.45, color=color)

        # End rings (solid outlines)
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                np.full(n, z_offset), color='navy', linewidth=1.2)
        ax.plot(r * np.cos(theta), r * np.sin(theta),
                np.full(n, z_offset + length), color='navy', linewidth=1.2)

        # Cap fill
        hole_r = (center_hole / 2) if center_hole else 0
        for ri in np.linspace(hole_r, r, 6):
            ax.plot(ri * np.cos(theta), ri * np.sin(theta),
                    np.full(n, z_offset + length), color=color, alpha=0.08)

        # ─── Draw fillet arc at transition to NEXT step ───────────
        if fillet_r and fillet_r > 0 and idx < len(steps) - 1:
            next_r = steps[idx + 1]["diameter"] / 2
            fillet_z = z_offset + length  # transition Z position
            # Draw fillet indicator arcs at transition
            n_arc = 20
            if r > next_r:
                # Step down: fillet on the outer side
                arc_angles = np.linspace(0, np.pi / 2, n_arc)
                fillet_x_offset = next_r + fillet_r * (1 - np.cos(arc_angles))
                fillet_z_offset = fillet_z - fillet_r * np.sin(arc_angles)
                # Clamp fillet visual to not exceed actual radius difference
                fillet_x_offset = np.clip(fillet_x_offset, next_r, r)
            else:
                # Step up: fillet on the outer side
                arc_angles = np.linspace(0, np.pi / 2, n_arc)
                fillet_x_offset = r + fillet_r * (1 - np.cos(arc_angles))
                fillet_z_offset = fillet_z + fillet_r * np.sin(arc_angles)
                fillet_x_offset = np.clip(fillet_x_offset, r, next_r)

            # Draw fillet arcs around the circumference
            for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                fx = fillet_x_offset * np.cos(angle)
                fy = fillet_x_offset * np.sin(angle)
                ax.plot(fx, fy, fillet_z_offset, color='orange', linewidth=1.5, alpha=0.7)

            # Draw a highlighted ring at the fillet zone
            fillet_mid_r = (r + next_r) / 2
            ax.plot(fillet_mid_r * np.cos(theta), fillet_mid_r * np.sin(theta),
                    np.full(n, fillet_z), color='orange', linewidth=2.0, alpha=0.8)

        z_offset += length

    # ─── Draw through-hole ────────────────────────────────────────
    if center_hole and center_hole > 0:
        hr = center_hole / 2
        # Draw hole cylinder surface (inner bore)
        z_bore = np.linspace(0, total_length, 20)
        theta_grid_bore, z_grid_bore = np.meshgrid(theta, z_bore)
        x_bore = hr * np.cos(theta_grid_bore)
        y_bore = hr * np.sin(theta_grid_bore)
        ax.plot_surface(x_bore, y_bore, z_grid_bore, alpha=0.3, color='indianred')

        # Hole end rings
        ax.plot(hr * np.cos(theta), hr * np.sin(theta),
                np.zeros(n), color='darkred', linewidth=1.5)
        ax.plot(hr * np.cos(theta), hr * np.sin(theta),
                np.full(n, total_length), color='darkred', linewidth=1.5)

        # Dashed axis line
        ax.plot([0, 0], [0, 0], [0, total_length], 'r--', linewidth=0.8, alpha=0.5)


def _draw_flange(ax, mesh):
    """Draw a flange with bolt holes."""
    od = mesh["outer_diameter"]
    iid = mesh["inner_diameter"]
    t = mesh["thickness"]
    bcd = mesh["bolt_circle_diameter"]
    bhd = mesh["bolt_hole_diameter"]
    nb = mesh["num_bolts"]
    n = 60
    theta = np.linspace(0, 2 * np.pi, n)

    or_ = od / 2
    ir = iid / 2

    # Outer cylinder
    z = np.linspace(0, t, 10)
    theta_grid, z_grid = np.meshgrid(theta, z)
    ax.plot_surface(or_ * np.cos(theta_grid), or_ * np.sin(theta_grid), z_grid,
                    alpha=0.35, color='steelblue')

    # Inner hole
    ax.plot_surface(ir * np.cos(theta_grid), ir * np.sin(theta_grid), z_grid,
                    alpha=0.35, color='coral')

    # Top and bottom rings
    for zz in [0, t]:
        ax.plot(or_ * np.cos(theta), or_ * np.sin(theta), np.full(n, zz), 'navy', linewidth=1.5)
        ax.plot(ir * np.cos(theta), ir * np.sin(theta), np.full(n, zz), 'darkred', linewidth=1.5)

    # Bolt holes
    br = bcd / 2
    bhr = bhd / 2
    bolt_theta = np.linspace(0, 2 * np.pi, n)
    for i in range(nb):
        angle = 2 * np.pi * i / nb
        cx = br * np.cos(angle)
        cy = br * np.sin(angle)
        # Draw bolt hole circles on top and bottom
        for zz in [0, t]:
            ax.plot(cx + bhr * np.cos(bolt_theta), cy + bhr * np.sin(bolt_theta),
                    np.full(n, zz), 'r-', linewidth=1.5)
        # Bolt hole center mark
        ax.plot([cx, cx], [cy, cy], [0, t], 'r--', linewidth=0.8, alpha=0.5)

    # Fill top face
    for ri in np.linspace(ir, or_, 10):
        ax.plot(ri * np.cos(theta), ri * np.sin(theta), np.full(n, t),
                color='steelblue', alpha=0.08)


def _draw_gear_blank(ax, mesh):
    """Draw a gear blank with teeth profile indication."""
    od = mesh["outer_diameter"]
    bore = mesh["bore_diameter"]
    fw = mesh["face_width"]
    nt = mesh["num_teeth"]
    hub_d = mesh.get("hub_diameter")
    hub_l = mesh.get("hub_length")

    or_ = od / 2
    br = bore / 2
    n = 80
    theta = np.linspace(0, 2 * np.pi, n)

    # Main disc
    z = np.linspace(0, fw, 10)
    theta_grid, z_grid = np.meshgrid(theta, z)
    ax.plot_surface(or_ * np.cos(theta_grid), or_ * np.sin(theta_grid), z_grid,
                    alpha=0.3, color='goldenrod')

    # Bore
    ax.plot_surface(br * np.cos(theta_grid), br * np.sin(theta_grid), z_grid,
                    alpha=0.3, color='darkred')

    # Outline rings
    for zz in [0, fw]:
        ax.plot(or_ * np.cos(theta), or_ * np.sin(theta), np.full(n, zz), 'darkgoldenrod', linewidth=2)
        ax.plot(br * np.cos(theta), br * np.sin(theta), np.full(n, zz), 'darkred', linewidth=1.5)

    # Teeth indicators (simplified as radial lines on top face)
    tooth_depth = or_ * 0.08  # Visual tooth depth
    for i in range(nt):
        angle = 2 * np.pi * i / nt
        x1 = (or_ - tooth_depth) * np.cos(angle)
        y1 = (or_ - tooth_depth) * np.sin(angle)
        x2 = (or_ + tooth_depth * 0.5) * np.cos(angle)
        y2 = (or_ + tooth_depth * 0.5) * np.sin(angle)
        for zz in [0, fw]:
            ax.plot([x1, x2], [y1, y2], [zz, zz], color='darkgoldenrod', linewidth=0.8)

    # Hub (if present)
    if hub_d and hub_l and hub_d > bore:
        hr = hub_d / 2
        hz = np.linspace(fw, fw + hub_l, 8)
        theta_grid_h, z_grid_h = np.meshgrid(theta, hz)
        ax.plot_surface(hr * np.cos(theta_grid_h), hr * np.sin(theta_grid_h), z_grid_h,
                        alpha=0.35, color='sienna')
        ax.plot(hr * np.cos(theta), hr * np.sin(theta), np.full(n, fw + hub_l), 'saddlebrown', linewidth=1.5)

    # Fill top face
    for ri in np.linspace(br, or_, 8):
        ax.plot(ri * np.cos(theta), ri * np.sin(theta), np.full(n, fw),
                color='goldenrod', alpha=0.06)


def _draw_assembly(ax, mesh):
    """Draw a multi-feature assembly: base body + bosses + holes."""
    base_type = mesh["base_type"]
    bh = mesh["base_height"]
    features = mesh.get("features", [])
    n = 50
    theta = np.linspace(0, 2 * np.pi, n)

    # ─── Draw base body ───────────────────────────────────────────
    if base_type == "box":
        bl = mesh["base_length"]
        bw = mesh["base_width"]
        hl, hw = bl / 2, bw / 2

        # Box faces
        verts = np.array([
            [-hl, -hw, 0], [hl, -hw, 0], [hl, hw, 0], [-hl, hw, 0],
            [-hl, -hw, bh], [hl, -hw, bh], [hl, hw, bh], [-hl, hw, bh],
        ])
        face_idx = [
            [0, 1, 2, 3], [4, 5, 6, 7],
            [0, 1, 5, 4], [2, 3, 7, 6],
            [0, 3, 7, 4], [1, 2, 6, 5],
        ]
        faces = [[verts[i] for i in f] for f in face_idx]
        poly = Poly3DCollection(faces, alpha=0.25, facecolor='#5a8abf', edgecolor='navy', linewidth=1)
        ax.add_collection3d(poly)
        ax.scatter(verts[:, 0], verts[:, 1], verts[:, 2], alpha=0)

        # Dimension labels
        ax.text(0, -hw - bw * 0.08, bh / 2, f'{bl}mm', color='white', fontsize=7, ha='center')
        ax.text(hl + bl * 0.05, 0, bh / 2, f'{bw}mm', color='white', fontsize=7, ha='center')

    elif base_type == "cylinder":
        br = mesh.get("base_radius", 50)
        z_vals = np.linspace(0, bh, 12)
        tg, zg = np.meshgrid(theta, z_vals)
        ax.plot_surface(br * np.cos(tg), br * np.sin(tg), zg, alpha=0.3, color='#5a8abf')
        ax.plot(br * np.cos(theta), br * np.sin(theta), np.zeros(n), 'navy', linewidth=1.2)
        ax.plot(br * np.cos(theta), br * np.sin(theta), np.full(n, bh), 'navy', linewidth=1.2)

    # ─── Draw features ────────────────────────────────────────────
    for feat in features:
        ft = feat["feature_type"]
        pos = feat.get("position", [0, 0, 0])
        px, py, pz = pos[0], pos[1], pos[2]

        if ft == "boss_cylinder":
            d = feat.get("diameter", 40)
            h = feat.get("height", 30)
            r = d / 2
            # Boss surface
            z_vals = np.linspace(pz, pz + h, 12)
            tg, zg = np.meshgrid(theta, z_vals)
            ax.plot_surface(px + r * np.cos(tg), py + r * np.sin(tg), zg,
                            alpha=0.4, color='#7ab648')
            # Boss rings
            ax.plot(px + r * np.cos(theta), py + r * np.sin(theta),
                    np.full(n, pz), color='darkgreen', linewidth=1.5)
            ax.plot(px + r * np.cos(theta), py + r * np.sin(theta),
                    np.full(n, pz + h), color='darkgreen', linewidth=1.5)
            # Top fill
            for ri in np.linspace(0, r, 5):
                ax.plot(px + ri * np.cos(theta), py + ri * np.sin(theta),
                        np.full(n, pz + h), color='#7ab648', alpha=0.08)

        elif ft in ("hole_through", "hole_blind"):
            d = feat.get("diameter", 10)
            h = feat.get("height", bh)
            r = d / 2
            # Hole cylinder (inner surface shown in red)
            z_vals = np.linspace(pz, pz + h, 10)
            tg, zg = np.meshgrid(theta, z_vals)
            ax.plot_surface(px + r * np.cos(tg), py + r * np.sin(tg), zg,
                            alpha=0.35, color='indianred')
            # Hole rings
            ax.plot(px + r * np.cos(theta), py + r * np.sin(theta),
                    np.full(n, pz), color='darkred', linewidth=1.3)
            ax.plot(px + r * np.cos(theta), py + r * np.sin(theta),
                    np.full(n, pz + h), color='darkred', linewidth=1.3)

        elif ft == "pad_box":
            pl = feat.get("length", 20)
            pw = feat.get("width", 20)
            ph = feat.get("height", 10)
            phl, phw = pl / 2, pw / 2
            v = np.array([
                [px - phl, py - phw, pz], [px + phl, py - phw, pz],
                [px + phl, py + phw, pz], [px - phl, py + phw, pz],
                [px - phl, py - phw, pz + ph], [px + phl, py - phw, pz + ph],
                [px + phl, py + phw, pz + ph], [px - phl, py + phw, pz + ph],
            ])
            fi = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5]]
            pad_faces = [[v[i] for i in f] for f in fi]
            ax.add_collection3d(Poly3DCollection(pad_faces, alpha=0.3, facecolor='#c8a040', edgecolor='#806020', linewidth=0.8))


def _draw_pipe(ax, mesh):
    """Draw a hollow pipe / tube."""
    od, iid, length = mesh["outer_diameter"], mesh["inner_diameter"], mesh["length"]
    or_, ir = od / 2, iid / 2
    n = 50
    theta = np.linspace(0, 2 * np.pi, n)

    # Outer surface
    z = np.linspace(0, length, 15)
    tg, zg = np.meshgrid(theta, z)
    ax.plot_surface(or_ * np.cos(tg), or_ * np.sin(tg), zg, alpha=0.35, color='steelblue')
    # Inner surface
    ax.plot_surface(ir * np.cos(tg), ir * np.sin(tg), zg, alpha=0.3, color='indianred')
    # End rings
    for zz in [0, length]:
        ax.plot(or_ * np.cos(theta), or_ * np.sin(theta), np.full(n, zz), 'navy', linewidth=1.5)
        ax.plot(ir * np.cos(theta), ir * np.sin(theta), np.full(n, zz), 'darkred', linewidth=1.2)
    # Top annular face
    for ri in np.linspace(ir, or_, 6):
        ax.plot(ri * np.cos(theta), ri * np.sin(theta), np.full(n, length), color='steelblue', alpha=0.08)


def _draw_l_bracket(ax, mesh):
    """Draw an L-shaped bracket."""
    a1 = mesh["arm1_length"]
    a2 = mesh["arm2_length"]
    w = mesh["width"]
    t = mesh["thickness"]
    hw = w / 2

    # Arm 1 (horizontal)
    v1 = np.array([
        [0, -hw, 0], [a1, -hw, 0], [a1, hw, 0], [0, hw, 0],
        [0, -hw, t], [a1, -hw, t], [a1, hw, t], [0, hw, t],
    ])
    # Arm 2 (vertical, from origin going up)
    v2 = np.array([
        [0, -hw, 0], [t, -hw, 0], [t, hw, 0], [0, hw, 0],
        [0, -hw, a2], [t, -hw, a2], [t, hw, a2], [0, hw, a2],
    ])
    fi = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,3,7,4],[1,2,6,5]]
    for verts, color in [(v1, '#5a8abf'), (v2, '#4a90d9')]:
        faces = [[verts[i] for i in f] for f in fi]
        ax.add_collection3d(Poly3DCollection(faces, alpha=0.35, facecolor=color, edgecolor='navy', linewidth=0.8))
    ax.scatter(np.concatenate([v1[:,0], v2[:,0]]), np.concatenate([v1[:,1], v2[:,1]]),
               np.concatenate([v1[:,2], v2[:,2]]), alpha=0)

    # Holes if present
    hd = mesh.get("hole_diameter")
    if hd and hd > 0:
        hr = hd / 2
        theta = np.linspace(0, 2 * np.pi, 30)
        # Hole in arm1
        hx, hz = a1 / 2, t / 2
        for yy in [-hw, hw]:
            ax.plot(hx + hr * np.cos(theta), np.full(30, yy), hz + hr * np.sin(theta), 'r-', linewidth=1)


def _draw_washer(ax, mesh):
    """Draw a flat washer (annular disc)."""
    od, iid, t = mesh["outer_diameter"], mesh["inner_diameter"], mesh["thickness"]
    or_, ir = od / 2, iid / 2
    n = 50
    theta = np.linspace(0, 2 * np.pi, n)

    # Outer surface
    z = np.linspace(0, t, 6)
    tg, zg = np.meshgrid(theta, z)
    ax.plot_surface(or_ * np.cos(tg), or_ * np.sin(tg), zg, alpha=0.4, color='goldenrod')
    # Inner surface
    ax.plot_surface(ir * np.cos(tg), ir * np.sin(tg), zg, alpha=0.35, color='darkgoldenrod')
    # Rings
    for zz in [0, t]:
        ax.plot(or_ * np.cos(theta), or_ * np.sin(theta), np.full(n, zz), 'saddlebrown', linewidth=1.5)
        ax.plot(ir * np.cos(theta), ir * np.sin(theta), np.full(n, zz), 'saddlebrown', linewidth=1.2)
    # Top face fill
    for ri in np.linspace(ir, or_, 8):
        ax.plot(ri * np.cos(theta), ri * np.sin(theta), np.full(n, t), color='goldenrod', alpha=0.06)


def _draw_bearing_housing(ax, mesh):
    """Draw a bearing housing / pillow block."""
    bore = mesh["bore_diameter"]
    ow = mesh["outer_width"]
    oh = mesh["outer_height"]
    hl = mesh["housing_length"]
    br = bore / 2
    n = 50
    theta = np.linspace(0, 2 * np.pi, n)
    hw, hh = ow / 2, oh / 2
    hhl = hl / 2

    # Rectangular block body
    v = np.array([
        [-hw, -hhl, 0], [hw, -hhl, 0], [hw, hhl, 0], [-hw, hhl, 0],
        [-hw, -hhl, oh], [hw, -hhl, oh], [hw, hhl, oh], [-hw, hhl, oh],
    ])
    fi = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[0,3,7,4],[1,2,6,5]]
    faces = [[v[i] for i in f] for f in fi]
    ax.add_collection3d(Poly3DCollection(faces, alpha=0.25, facecolor='#708090', edgecolor='#2f4f4f', linewidth=1))
    ax.scatter(v[:, 0], v[:, 1], v[:, 2], alpha=0)

    # Bore hole through the center (along Y axis at Z=oh/2)
    bore_z = oh / 2
    y_vals = np.linspace(-hhl, hhl, 15)
    tg, yg = np.meshgrid(theta, y_vals)
    bx = br * np.cos(tg)
    bz = bore_z + br * np.sin(tg)
    ax.plot_surface(bx, yg, bz, alpha=0.35, color='indianred')

    # Bore rings at ends
    for yy in [-hhl, hhl]:
        ax.plot(br * np.cos(theta), np.full(n, yy), bore_z + br * np.sin(theta), 'darkred', linewidth=1.5)

    # Bolt holes
    bhd = mesh.get("bolt_hole_diameter")
    bs = mesh.get("bolt_spacing")
    if bhd and bs:
        bhr = bhd / 2
        for sx in [-1, 1]:
            bx_pos = sx * bs / 2
            for zz in [0]:
                ax.plot(bx_pos + bhr * np.cos(theta), np.zeros(n), bhr * np.sin(theta), 'r-', linewidth=1.2)


def _draw_subtraction_indicator(ax, sub, parent_mesh):
    """Draw a dashed wireframe indicating a boolean subtraction."""
    n = 30
    theta = np.linspace(0, 2 * np.pi, n)
    offset = sub.get("offset", [0, 0, 0])

    if sub["tool_type"] == "cylinder" and sub.get("radius"):
        r = sub["radius"]
        h = sub.get("height", parent_mesh.get("height", 50))
        ox, oy, oz = offset
        for zz in [oz, oz + h]:
            ax.plot(ox + r * np.cos(theta), oy + r * np.sin(theta),
                    np.full(n, zz), 'r--', linewidth=1.5, alpha=0.7)
        # Vertical dashed lines
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            ax.plot([ox + r * np.cos(angle)] * 2, [oy + r * np.sin(angle)] * 2,
                    [oz, oz + h], 'r--', linewidth=0.8, alpha=0.5)


def _set_3d_equal_aspect(ax):
    """Set equal aspect ratio for 3D plot."""
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    center = np.mean(limits, axis=1)
    max_range = np.max(limits[:, 1] - limits[:, 0]) / 2
    if max_range == 0:
        max_range = 1
    ax.set_xlim3d([center[0] - max_range, center[0] + max_range])
    ax.set_ylim3d([center[1] - max_range, center[1] + max_range])
    ax.set_zlim3d([center[2] - max_range, center[2] + max_range])

