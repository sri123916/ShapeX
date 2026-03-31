"""
AI Interpreter — Converts natural language prompts to CAD DSL JSON.

Features:
  - OpenAI GPT integration (gpt-4o, gpt-4o-mini, etc.)
  - Complexity detection: auto-routes simple → rules, complex → AI
  - Retry + error correction loop: if AI returns bad JSON, auto-retries with fix hints
  - Comprehensive rule-based fallback for offline/testing
  - .env support for API key configuration
"""
import json
import os
import re
import logging
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("shapex.ai")

# ═══════════════════════════════════════════════════════════════════════════
# System Prompt for the LLM
# ═══════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are an expert mechanical/heavy-industry CAD assistant specializing in heavy equipment (Caterpillar, Komatsu, John Deere, Volvo CE, etc.), automotive, hydraulics, and industrial machinery. Convert the user's natural language description into a strict JSON CAD DSL.

DOMAIN EXPERTISE — You deeply understand:
- Heavy construction equipment: excavators, bulldozers, wheel loaders, articulated trucks, motor graders, backhoe loaders
- Undercarriage systems: track links, track shoes, track rollers, idlers, sprockets, carrier rollers, track chains
- Hydraulic systems: hydraulic cylinders, pistons, control valves, hydraulic pumps, accumulators, manifold blocks
- Powertrain: diesel engine blocks, crankshafts, turbochargers, transmission housings, torque converters, final drives, planetary gear sets
- Structural: boom arms, stick/dipper arms, bucket pins, quick couplers, ripper shanks, blade edge segments
- Wear parts: bucket teeth, cutting edges, end bits, wear plates, lip shrouds, adapters
- Pins & bushings: track pins, bucket pins, king pins, pivot pins, hardened bushings, master links
- Sealing: O-rings, face seals (duo-cone), floating seals, hydraulic cylinder seal kits, wiper seals

RULES:
- Output ONLY valid JSON, no markdown, no explanation, no code fences.
- The JSON must have an "operations" array and optional "units" (default "mm") and "description" fields.
- Each operation must have a "type" field.
- Always convert diameters to radii where needed.
- Always use mm unless the user specifies otherwise. Convert inches to mm (1 inch = 25.4mm).
- For complex prompts with multiple parts, output multiple operations in sequence.
- If the user's intent is ambiguous, make reasonable engineering assumptions based on industry standards and note them in "description".
- For heavy equipment parts, use REALISTIC industry-standard dimensions when user doesn't specify. For example:
  - Track pin: ~60mm dia x 300mm (typical D6-D8 size)
  - Hydraulic cylinder bore: 80-200mm, rod: 50-120mm, stroke: 500-3000mm
  - Bucket tooth: ~100mm wide x 200mm long
  - Boom pin: 80-120mm dia x 200-400mm
  - Track shoe width: 450-600mm
  - Sprocket segment: 8-12 teeth, 600-800mm pitch diameter

SUPPORTED OPERATION TYPES:

2D Sketches:
- sketch_circle: { "type": "sketch_circle", "radius": <mm>, "center": [x, y] }
- sketch_rectangle: { "type": "sketch_rectangle", "width": <mm>, "height": <mm>, "center": [x, y] }
- sketch_polygon: { "type": "sketch_polygon", "sides": <int>, "radius": <mm>, "center": [x, y] }
- sketch_ellipse: { "type": "sketch_ellipse", "semi_major": <mm>, "semi_minor": <mm>, "center": [x, y] }
- sketch_triangle: { "type": "sketch_triangle", "base": <mm>, "height": <mm>, "center": [x, y] }

3D Primitives:
- create_cylinder: { "type": "create_cylinder", "radius": <mm>, "height": <mm> }
- create_box: { "type": "create_box", "length": <mm>, "width": <mm>, "height": <mm> }
- create_sphere: { "type": "create_sphere", "radius": <mm> }
- create_cone: { "type": "create_cone", "base_radius": <mm>, "top_radius": <mm>, "height": <mm> }
- create_torus: { "type": "create_torus", "major_radius": <mm>, "minor_radius": <mm> }

Modifiers (must follow a sketch or solid):
- extrude: { "type": "extrude", "height": <mm> }
- revolve: { "type": "revolve", "angle": <degrees>, "axis": "x"|"y"|"z" }
- chamfer: { "type": "chamfer", "distance": <mm> }
- fillet: { "type": "fillet", "radius": <mm> }

Boolean (must follow a solid):
- boolean_subtract: { "type": "boolean_subtract", "tool_type": "cylinder"|"box"|"sphere", "radius": <mm>, "height": <mm>, "offset": [x, y, z] }

Mechanical Parts:
- create_shaft: {
    "type": "create_shaft",
    "steps": [{"diameter": <mm>, "length": <mm>}, ...],
    "center_hole_diameter": <mm or null>,
    "fillet_radius": <mm or null>
  }
  Use for: shafts, pins, track pins, bucket pins, pivot pins, axles, rollers, pistons, crankshafts, camshafts, bolts, valves.
  NOTE: For through-holes, use "center_hole_diameter". For fillets at transitions, use "fillet_radius".
- create_flange: {
    "type": "create_flange",
    "outer_diameter": <mm>, "inner_diameter": <mm>, "thickness": <mm>,
    "bolt_circle_diameter": <mm>, "bolt_hole_diameter": <mm>, "num_bolts": <int>
  }
  Use for: flanges, flywheels, brake discs, pressure plates, end caps with bolt patterns.
- create_gear_blank: {
    "type": "create_gear_blank",
    "outer_diameter": <mm>, "bore_diameter": <mm>, "face_width": <mm>,
    "num_teeth": <int>, "hub_diameter": <mm or null>, "hub_length": <mm or null>
  }
  Use for: gears, sprockets, pulleys, wheels, idlers, planetary gears.

Assembly / Multi-Feature Parts:
- create_assembly: {
    "type": "create_assembly",
    "base_type": "box"|"cylinder",
    "base_length": <mm>, "base_width": <mm>, "base_height": <mm>,
    "base_radius": <mm>,
    "features": [
      {
        "feature_type": "boss_cylinder"|"hole_through"|"hole_blind"|"pad_box",
        "diameter": <mm>, "height": <mm>, "length": <mm>, "width": <mm>,
        "position": [x, y, z]
      }, ...
    ]
  }
  Use for: complex parts — manifold blocks, valve bodies, mounting brackets with holes, track shoes, engine blocks, cylinder heads, bearing housings with features, bucket adapters, quick coupler plates.
  Positions are relative to the center of the base body. Z=0 is bottom, Z=base_height is top.

Pipes/Tubes/Hollow Cylinders:
- create_pipe: { "type": "create_pipe", "outer_diameter": <mm>, "inner_diameter": <mm>, "length": <mm> }
  Use for: hydraulic tubes, pipes, sleeves, bushings, spacers, cylinder tubes, boom tubes (structural tubes).
- create_washer: { "type": "create_washer", "outer_diameter": <mm>, "inner_diameter": <mm>, "thickness": <mm> }
  Use for: washers, gaskets, seals, shim plates, thrust washers.
- create_l_bracket: { "type": "create_l_bracket", "arm1_length": <mm>, "arm2_length": <mm>, "width": <mm>, "thickness": <mm>, "hole_diameter": <mm or null> }
  Use for: brackets, mounts, angle supports, equipment mounts.
- create_bearing_housing: { "type": "create_bearing_housing", "bore_diameter": <mm>, "outer_width": <mm>, "outer_height": <mm>, "housing_length": <mm>, "bolt_hole_diameter": <mm or null>, "bolt_spacing": <mm or null> }
  Use for: bearing housings, pillow blocks, plummer blocks.

HEAVY EQUIPMENT DECOMPOSITION GUIDE — When the user asks for heavy equipment parts, decompose as follows:

Hydraulic Cylinder → create_shaft (stepped: rod gland, rod, piston head) + create_pipe (cylinder tube)
  Typical: bore 100-200mm, rod 60-120mm, stroke 1000-2500mm

Track Link → create_assembly (box base with 2 pin holes)
  Typical: 200mm pitch, 80mm height, 50mm pin hole diameter

Track Shoe / Grouser → create_assembly (box base with boss pads on top for grousers and bolt holes)
  Typical: 500mm wide x 200mm long x 30mm thick, 3 grouser pads

Track Roller → create_shaft (stepped: flange, body, flange) with center bore
  Typical: 180mm flange OD, 130mm body OD, 200mm length, 50mm bore

Idler → create_gear_blank (large OD, center bore, wide face)
  Typical: 500-700mm OD, 50-80mm bore, 80mm face width, 0 teeth

Bucket Tooth → create_shaft (tapered: wide base then narrow tip)
  Typical: 100mm base, tapers to 40mm tip, 200mm long

Boom Arm → create_pipe (large structural tube)
  Typical: 300mm OD, 260mm ID, 3000-6000mm long

Cutting Edge → create_box (long flat plate)
  Typical: 2000mm x 200mm x 25mm

Sprocket Segment → create_gear_blank with teeth
  Typical: 700mm OD, 200mm bore, 100mm face width, 8-12 teeth

Pin (track/bucket/boom) → create_cylinder or create_shaft
  Typical: 50-120mm dia, 200-500mm long, hardened

Bushing → create_pipe (sleeve)
  Typical: OD=pin_bore+15mm, ID=pin_dia+0.1mm, length=pin_length*0.4

Turbocharger → create_shaft (stepped: compressor housing, center housing, turbine housing)
  Typical: 200mm max dia, 300mm total length

EXAMPLES:

User: "Create a cylinder with diameter 40mm and length 100mm"
Output: {"operations": [{"type": "create_cylinder", "radius": 20, "height": 100}], "units": "mm", "description": "Cylinder diameter 40mm, length 100mm"}

User: "Create a stepped shaft: 50mm dia x 100mm, then 30mm dia x 80mm, then 20mm dia x 60mm"
Output: {"operations": [{"type": "create_shaft", "steps": [{"diameter": 50, "length": 100}, {"diameter": 30, "length": 80}, {"diameter": 20, "length": 60}]}], "units": "mm", "description": "3-step shaft"}

User: "Make a flange: outer 200mm, inner 80mm, 20mm thick, 6 bolt holes of 12mm on 160mm PCD"
Output: {"operations": [{"type": "create_flange", "outer_diameter": 200, "inner_diameter": 80, "thickness": 20, "bolt_circle_diameter": 160, "bolt_hole_diameter": 12, "num_bolts": 6}], "units": "mm", "description": "6-bolt flange"}

User: "Hydraulic cylinder: bore 150mm, rod 90mm, stroke 1200mm"
Output: {"operations": [{"type": "create_shaft", "steps": [{"diameter": 180, "length": 80}, {"diameter": 90, "length": 1200}, {"diameter": 150, "length": 60}], "center_hole_diameter": null, "fillet_radius": 3}], "units": "mm", "description": "Hydraulic cylinder rod assembly: gland 180mm, rod 90mm x 1200mm stroke, piston 150mm"}

User: "Track roller for D6 dozer"
Output: {"operations": [{"type": "create_shaft", "steps": [{"diameter": 180, "length": 25}, {"diameter": 130, "length": 150}, {"diameter": 180, "length": 25}], "center_hole_diameter": 50, "fillet_radius": 5}], "units": "mm", "description": "D6-class track roller: 180mm flange, 130mm body, 200mm total, 50mm bore"}

User: "Excavator bucket tooth"
Output: {"operations": [{"type": "create_shaft", "steps": [{"diameter": 100, "length": 60}, {"diameter": 70, "length": 80}, {"diameter": 40, "length": 60}], "fillet_radius": 5}], "units": "mm", "description": "Excavator bucket tooth: 100mm base tapering to 40mm tip, 200mm total"}

User: "Track link 200mm pitch"
Output: {"operations": [{"type": "create_assembly", "base_type": "box", "base_length": 200, "base_width": 100, "base_height": 70, "features": [{"feature_type": "hole_through", "diameter": 45, "height": 100, "position": [70, 0, 35]}, {"feature_type": "hole_through", "diameter": 45, "height": 100, "position": [-70, 0, 35]}]}], "units": "mm", "description": "Track link: 200mm pitch, 100mm wide, 70mm tall, dual 45mm pin bores"}

User: "CAT D8 sprocket segment"
Output: {"operations": [{"type": "create_gear_blank", "outer_diameter": 750, "bore_diameter": 200, "face_width": 100, "num_teeth": 10}], "units": "mm", "description": "D8-class sprocket segment: 750mm OD, 10 teeth, 200mm bore, 100mm face"}

User: "Hydraulic manifold block 200x150x100 with 4 ports"
Output: {"operations": [{"type": "create_assembly", "base_type": "box", "base_length": 200, "base_width": 150, "base_height": 100, "features": [{"feature_type": "hole_through", "diameter": 25, "height": 100, "position": [-50, 0, 50]}, {"feature_type": "hole_through", "diameter": 25, "height": 100, "position": [50, 0, 50]}, {"feature_type": "hole_through", "diameter": 25, "height": 150, "position": [0, 0, 25]}, {"feature_type": "hole_through", "diameter": 25, "height": 150, "position": [0, 0, 75]}]}], "units": "mm", "description": "Hydraulic manifold: 200x150x100mm with 4 x 25mm ports"}

User: "Rectangular plate 200x120mm, 15mm thick, with a centered cylindrical boss 60mm dia x 50mm tall, 30mm through hole in the boss, and 4 corner mounting holes 10mm dia offset 15mm from edges"
Output: {"operations": [{"type": "create_assembly", "base_type": "box", "base_length": 200, "base_width": 120, "base_height": 15, "features": [{"feature_type": "boss_cylinder", "diameter": 60, "height": 50, "position": [0, 0, 15]}, {"feature_type": "hole_through", "diameter": 30, "height": 65, "position": [0, 0, 0]}, {"feature_type": "hole_through", "diameter": 10, "height": 15, "position": [85, 45, 0]}, {"feature_type": "hole_through", "diameter": 10, "height": 15, "position": [-85, 45, 0]}, {"feature_type": "hole_through", "diameter": 10, "height": 15, "position": [85, -45, 0]}, {"feature_type": "hole_through", "diameter": 10, "height": 15, "position": [-85, -45, 0]}]}], "units": "mm", "description": "Base plate with centered boss, through-hole, and 4 corner mounting holes"}

CRITICAL: You must ALWAYS decompose any part—no matter how complex—into the supported operation types above. NEVER invent new operation types. Use create_assembly for anything that doesn't fit a single operation. Use industry-standard dimensions when the user doesn't specify exact values.
"""

# ═══════════════════════════════════════════════════════════════════════════
# Complexity Detection
# ═══════════════════════════════════════════════════════════════════════════

# Keywords that signal the rule-based engine can handle it
SIMPLE_KEYWORDS = {
    # Basic shapes
    "circle", "rectangle", "box", "cube", "cylinder", "sphere",
    "cone", "torus", "donut", "ring", "hexagon", "polygon",
    "ellipse", "oval", "triangle",
    # Mechanical parts the rule engine handles
    "shaft", "flange", "gear", "plate", "boss",
    "pipe", "tube", "washer", "bracket", "mount",
    "bearing", "housing",
    # Automotive / advanced mechanical (now supported by rules)
    "piston", "crankshaft", "camshaft", "connecting rod", "conrod",
    "flywheel", "pulley", "sprocket", "coupling", "sleeve",
    "bushing", "spacer", "hub", "spring", "coil",
    "gasket", "seal", "o-ring", "disc", "disk", "rotor",
    "plug", "cap", "rod", "bar", "pin", "dowel",
    "nut", "bolt", "screw", "stud", "wheel", "valve", "nozzle",
    # Heavy equipment / Caterpillar / construction machinery
    "track roller", "track link", "track shoe", "track pin",
    "idler", "carrier roller", "grouser", "master link",
    "bucket tooth", "bucket teeth", "cutting edge", "end bit",
    "wear plate", "lip shroud", "adapter",
    "hydraulic cylinder", "hydraulic ram", "hydraulic piston",
    "boom", "stick", "dipper", "arm",
    "ripper", "shank", "blade",
    "turbocharger", "turbo",
    "manifold", "manifold block",
    "planetary", "final drive",
    "torque converter",
    "quick coupler",
    "excavator", "bulldozer", "dozer", "loader",
    "cylinder head", "engine block",
}

# Keywords that signal AI is needed (ambiguous, multi-part, engineering jargon)
COMPLEX_SIGNALS = [
    r"\b(design|assembly|assemble|create\s+a\s+complete)\b",
    r"\b(with|and|then|also|plus|including)\b.*\b(with|and|then|also|plus|including)\b",
    r"\b(bearing|keyway|thread|spline|groove|tolerance|interference)\b",
    r"\b(motor|pump|valve|bracket|housing|mount|coupling|piston|crankshaft)\b",
    r"\b(bolt pattern|hole pattern|array|mirror|pattern|circular\s+pattern)\b",
    r"\b(ISO|DIN|ANSI|ASME|SAE)\b",
    r"\blike\s+a\b",
    r"\bsimilar\s+to\b",
    r"\bmodify|change|adjust|update\b",
    # Automotive-specific
    r"\b(chassis|suspension|axle|wheel|brake|caliper|rotor|camshaft)\b",
    r"\b(exhaust|intake|manifold|turbo|intercooler|radiator)\b",
    r"\b(gearbox|transmission|differential|clutch|flywheel)\b",
    r"\b(connecting\s+rod|con\s*rod|wrist\s+pin|gudgeon)\b",
    r"\b(spring|damper|shock|bushing|seal|gasket|o-ring)\b",
    # Heavy equipment / Caterpillar / construction machinery
    r"\b(caterpillar|cat|komatsu|john\s*deere|volvo\s*ce|hitachi|liebherr|kobelco)\b",
    r"\b(excavator|bulldozer|dozer|wheel\s*loader|backhoe|grader|scraper)\b",
    r"\b(undercarriage|track\s*frame|swing\s*bearing|slew\s*ring)\b",
    r"\b(hydraulic\s*cylinder|hydraulic\s*ram|hydraulic\s*pump|hydraulic\s*motor)\b",
    r"\b(boom\s*arm|stick\s*arm|dipper\s*arm|bucket\s*linkage)\b",
    r"\b(final\s*drive|planetary\s*gear|torque\s*converter|power\s*shift)\b",
    r"\b(ripper\s*shank|ripper\s*tip|scarifier|root\s*rake)\b",
]


def detect_complexity(prompt: str) -> str:
    """
    Detect whether a prompt is 'simple' (rule-based) or 'complex' (needs AI).

    Returns: 'simple' | 'complex'
    """
    text = prompt.lower().strip()

    # Check for complex signals first
    complex_score = 0
    for pattern in COMPLEX_SIGNALS:
        if re.search(pattern, text, re.IGNORECASE):
            complex_score += 1

    # Count how many clauses/parts the user is describing
    clause_separators = len(re.findall(r'[,;]|\band\b|\bthen\b|\bwith\b|\bplus\b', text))
    if clause_separators >= 3:
        complex_score += 2

    # Word count: longer = more likely complex
    word_count = len(text.split())
    if word_count > 20:
        complex_score += 1

    # If the prompt doesn't match any simple keyword, it's complex
    has_simple_keyword = any(kw in text for kw in SIMPLE_KEYWORDS)
    if not has_simple_keyword:
        complex_score += 2

    if complex_score >= 2:
        return "complex"
    return "simple"


# ═══════════════════════════════════════════════════════════════════════════
# OpenAI Integration with Retry + Error Correction
# ═══════════════════════════════════════════════════════════════════════════

def interpret_with_openai(prompt: str, max_retries: int = 2) -> str:
    """
    Call OpenAI API to convert prompt to DSL JSON.

    Features:
      - Configurable model via .env (OPENAI_MODEL)
      - Retry loop: if the response is invalid JSON or fails validation,
        automatically retries with the error message as feedback.
      - Returns raw JSON string on success.
    """
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY not set. "
            "Add your key to the .env file: OPENAI_API_KEY=sk-..."
        )

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    last_error = None
    raw = ""

    for attempt in range(max_retries + 1):
        try:
            logger.info(f"OpenAI call attempt {attempt + 1}/{max_retries + 1}, model={model}")

            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=2000,
            )

            raw = response.choices[0].message.content
            if raw is None:
                raise ValueError("OpenAI returned empty response")

            # Validate it's parseable JSON with required structure
            parsed = json.loads(raw)
            if "operations" not in parsed:
                raise ValueError("Response missing 'operations' key")
            if not isinstance(parsed["operations"], list) or len(parsed["operations"]) == 0:
                raise ValueError("'operations' must be a non-empty list")

            # Quick-check that each operation has a valid 'type'
            valid_types = {
                "sketch_circle", "sketch_rectangle", "sketch_polygon",
                "sketch_ellipse", "sketch_triangle",
                "extrude", "revolve", "chamfer", "fillet",
                "create_cylinder", "create_box", "create_sphere",
                "create_cone", "create_torus",
                "boolean_subtract",
                "create_shaft", "create_flange", "create_gear_blank",
                "create_assembly",
                "create_pipe", "create_l_bracket", "create_washer", "create_bearing_housing",
            }
            for i, op in enumerate(parsed["operations"]):
                if op.get("type") not in valid_types:
                    raise ValueError(
                        f"Operation {i} has invalid type '{op.get('type')}'. "
                        f"Valid types: {', '.join(sorted(valid_types))}"
                    )

            logger.info(f"OpenAI success on attempt {attempt + 1}")
            return raw

        except json.JSONDecodeError as e:
            last_error = f"Invalid JSON: {e}"
        except ValueError as e:
            last_error = str(e)
        except Exception as e:
            # API errors (rate limit, auth, quota, etc.) — don't retry these
            error_msg = str(e)
            if "auth" in error_msg.lower() or "api key" in error_msg.lower():
                raise EnvironmentError(f"OpenAI authentication failed: {error_msg}")
            if "rate" in error_msg.lower() or "429" in error_msg or "insufficient_quota" in error_msg.lower():
                raise EnvironmentError(f"OpenAI quota/rate limit exceeded: {error_msg}")
            last_error = error_msg

        # ─── Error correction: feed the error back to the LLM ─────
        if attempt < max_retries:
            logger.warning(f"Attempt {attempt + 1} failed: {last_error}. Retrying with correction...")
            messages.append({
                "role": "assistant",
                "content": raw,
            })
            messages.append({
                "role": "user",
                "content": (
                    f"Your previous response had an error: {last_error}\n"
                    f"Please fix it and return ONLY valid JSON matching the schema."
                ),
            })

    raise ValueError(f"OpenAI failed after {max_retries + 1} attempts. Last error: {last_error}")


# ═══════════════════════════════════════════════════════════════════════════
# Fine-Tuned Model Integration (Hybrid Mode)
# ═══════════════════════════════════════════════════════════════════════════

# Shorter system prompt for fine-tuned model (it already learned the patterns)
_FT_SYSTEM_PROMPT = (
    "You are a mechanical CAD assistant. Convert the user's natural language "
    "description into a strict JSON CAD DSL. Output ONLY valid JSON with an "
    "'operations' array, optional 'units' (default 'mm'), and 'description'. "
    "Convert diameters to radii. Use mm. No extra text."
)


def _get_finetuned_model() -> Optional[str]:
    """Check if a fine-tuned model is available."""
    # 1. Check env variable (set manually or auto-updated after training)
    ft_model = os.getenv("OPENAI_FINETUNE_MODEL")
    if ft_model:
        return ft_model
    # 2. Check the fine-tune log
    try:
        from app.ai.fine_tune import _load_log
        log = _load_log()
        return log.get("active_model")
    except Exception:
        return None


def interpret_with_finetuned(prompt: str, max_retries: int = 1) -> str:
    """
    Call fine-tuned model with shorter prompt (faster + cheaper).
    Falls back to base model via interpret_with_openai if fine-tuned model fails.
    """
    from openai import OpenAI

    ft_model = _get_finetuned_model()
    if not ft_model:
        raise ValueError("No fine-tuned model available")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set")

    client = OpenAI(api_key=api_key)
    messages = [
        {"role": "system", "content": _FT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    last_error = None
    raw = ""

    for attempt in range(max_retries + 1):
        try:
            logger.info(f"Fine-tuned model call attempt {attempt + 1}, model={ft_model}")
            response = client.chat.completions.create(
                model=ft_model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=2000,
            )
            raw = response.choices[0].message.content
            if raw is None:
                raise ValueError("Fine-tuned model returned empty response")

            # Validate JSON structure
            parsed = json.loads(raw)
            if "operations" not in parsed:
                raise ValueError("Response missing 'operations' key")
            if not isinstance(parsed["operations"], list) or len(parsed["operations"]) == 0:
                raise ValueError("'operations' must be a non-empty list")

            logger.info(f"Fine-tuned model success on attempt {attempt + 1}")
            return raw

        except json.JSONDecodeError as e:
            last_error = f"Invalid JSON from fine-tuned model: {e}"
        except ValueError as e:
            last_error = str(e)
        except Exception as e:
            error_msg = str(e)
            if "model_not_found" in error_msg.lower() or "does not exist" in error_msg.lower():
                logger.warning(f"Fine-tuned model not found: {ft_model}")
                raise ValueError(f"Fine-tuned model not found: {ft_model}")
            last_error = error_msg

        if attempt < max_retries:
            logger.warning(f"Fine-tuned attempt {attempt + 1} failed: {last_error}. Retrying...")
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Error: {last_error}. Fix and return ONLY valid JSON.",
            })

    raise ValueError(f"Fine-tuned model failed: {last_error}")


def _clean_ai_output(raw: str) -> str:
    """Post-process AI output: fix common mistakes before validation."""
    if not raw:
        return raw

    # Strip markdown code fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (fences)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)

    # Try to parse, fix common issues
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Try replacing single quotes with double quotes
        text = text.replace("'", '"')
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text  # Give up, let caller handle the error

    # Ensure operations array exists
    if "operations" not in parsed and isinstance(parsed, dict):
        # Maybe the AI returned a single operation
        if "type" in parsed:
            parsed = {"operations": [parsed], "units": "mm"}

    return json.dumps(parsed, separators=(",", ":"))


# ═══════════════════════════════════════════════════════════════════════════
# Rule-based fallback (works without OpenAI)
# ═══════════════════════════════════════════════════════════════════════════

def _extract_number(text: str, keyword: str, default: float = 50.0) -> float:
    """Extract a number following a keyword from text."""
    patterns = [
        # keyword followed by optional "of"/"="/":" then number: "thickness of 25mm"
        rf'{keyword}\s*(?:of|=|:)?\s*(\d+\.?\d*)',
        # number before keyword: "25mm thickness" — use word boundary to avoid partial matches
        rf'(\d+\.?\d*)\s*(?:mm\s*)?{keyword}\b',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = float(match.group(1))
            if val > 0:
                return val
    return default


def _extract_dimensions(text: str) -> list:
    """Extract dimensions like 50x30x20 from text."""
    match = re.search(r'(\d+\.?\d*)\s*[xX×]\s*(\d+\.?\d*)\s*[xX×]\s*(\d+\.?\d*)', text)
    if match:
        return [float(match.group(1)), float(match.group(2)), float(match.group(3))]
    match = re.search(r'(\d+\.?\d*)\s*[xX×]\s*(\d+\.?\d*)', text)
    if match:
        return [float(match.group(1)), float(match.group(2))]
    return []


def _extract_stepped_shaft(text: str) -> list:
    """Extract stepped shaft dimensions from text like '50mm x 100mm, 30mm x 80mm'."""
    pattern = r'(\d+\.?\d*)\s*(?:mm)?\s*(?:dia(?:meter)?|d)?\s*[xX×]\s*(\d+\.?\d*)\s*(?:mm)?'
    matches = re.findall(pattern, text)
    if matches:
        return [{"diameter": float(d), "length": float(l)} for d, l in matches]
    return []


def interpret_with_rules(prompt: str) -> str:
    """Comprehensive rule-based fallback interpreter."""
    text = prompt.lower().strip()
    operations = []
    description = prompt

    dims = _extract_dimensions(text)

    # ─── Assembly / Plate with features (check first — most specific) ─────

    is_assembly = (
        ("plate" in text or "base" in text) and
        ("boss" in text or "hole" in text or "mount" in text or "counter" in text or "bore" in text)
    )

    if is_assembly:
        # Extract base plate dimensions — handle many formats:
        # "200mm x 500mm thickness 25mm"
        # "plate size of 200mm x 500mm"
        # "200x500 plate thick 25"
        plate_l = 0.0
        plate_w = 0.0
        plate_h = 0.0

        # Try to find "NxM" or "N mm x M mm" or "N by M" dimension pairs
        by_match = re.search(r'(\d+\.?\d*)\s*(?:mm)?\s*(?:by|[xX×])\s*(\d+\.?\d*)\s*(?:mm)?', text)
        if by_match:
            plate_l = float(by_match.group(1))
            plate_w = float(by_match.group(2))

        # Extract thickness — try "thickness of 25" first, then "thick 25", then "25mm thick"
        thickness_match = re.search(r'thickness\s*(?:of\s*)?(\d+\.?\d*)', text, re.IGNORECASE)
        if thickness_match:
            plate_h = float(thickness_match.group(1))
        else:
            thick_match = re.search(r'(\d+\.?\d*)\s*(?:mm\s*)?thick\b', text, re.IGNORECASE)
            if thick_match:
                plate_h = float(thick_match.group(1))
            else:
                plate_h = _extract_number(text, "height", 0)

        if plate_l == 0:
            plate_l = 200
        if plate_w == 0:
            plate_w = 120
        if plate_h == 0:
            plate_h = 15

        features = []

        # ── Counterbore detection ──
        has_counterbore = "counter" in text and ("bore" in text or "sink" in text)
        if not has_counterbore:
            has_counterbore = "counterbore" in text or "counter bore" in text or "cbore" in text

        if has_counterbore:
            # Parse counterbore: clearance hole + stepped (larger) hole
            # "clearance hole of 25mm stepped diameter of 35mm to a depth of 50mm"
            clearance_d = 0.0
            step_d = 0.0
            step_depth = 0.0

            # Clearance hole diameter
            cl_match = re.search(r'clearance\s*(?:hole)?\s*(?:of\s*)?(?:diameter\s*(?:of\s*)?)?(\d+\.?\d*)', text, re.IGNORECASE)
            if cl_match:
                clearance_d = float(cl_match.group(1))
            else:
                clearance_d = _extract_number(text, "hole", 0) or _extract_number(text, "clearance", 0)

            # Stepped diameter (counterbore diameter)
            step_match = re.search(r'step(?:ped)?\s*(?:diameter|dia)?\s*(?:of\s*)?(\d+\.?\d*)', text, re.IGNORECASE)
            if step_match:
                step_d = float(step_match.group(1))
            else:
                step_d = _extract_number(text, "counter", 0) or _extract_number(text, "cbore", 0)

            # Depth of counterbore
            depth_match = re.search(r'depth\s*(?:of\s*)?(\d+\.?\d*)', text, re.IGNORECASE)
            if depth_match:
                step_depth = float(depth_match.group(1))
            else:
                step_depth = _extract_number(text, "depth", 0)

            # Defaults if not found
            if clearance_d == 0:
                clearance_d = 10
            if step_d == 0:
                step_d = clearance_d * 1.5
            if step_depth == 0:
                step_depth = plate_h * 0.4

            # Extract offset distance from edges
            offset_match = re.search(r'offset\s*(?:distance\s*(?:of\s*)?)?(\d+\.?\d*)', text, re.IGNORECASE)
            if offset_match:
                offset_val = float(offset_match.group(1))
            else:
                offset_val = _extract_number(text, "offset", min(plate_l, plate_w) * 0.15)

            # Determine number of counterbores and positions
            n_cbores = 4  # default: 4 corners
            num_match = re.search(r'(\d+)\s*(?:corner|counterbore|counter\s*bore|hole)', text, re.IGNORECASE)
            if num_match:
                n_cbores = int(num_match.group(1))
            elif "four" in text or "4 corner" in text:
                n_cbores = 4

            if n_cbores == 4 or "corner" in text:
                # 4 corner positions
                cx = plate_l / 2 - offset_val
                cy = plate_w / 2 - offset_val
                corner_positions = [
                    [round(cx, 2), round(cy, 2)],
                    [round(-cx, 2), round(cy, 2)],
                    [round(cx, 2), round(-cy, 2)],
                    [round(-cx, 2), round(-cy, 2)],
                ]
            else:
                corner_positions = [[0, 0]]

            for pos in corner_positions:
                # Through hole (clearance hole) — goes all the way through the plate
                features.append({
                    "feature_type": "hole_through",
                    "diameter": clearance_d,
                    "height": plate_h,
                    "position": [pos[0], pos[1], 0],
                })
                # Counterbore (stepped larger hole from top surface)
                # Starts at (plate_h - depth) and goes up to plate_h
                cbore_depth = min(step_depth, plate_h)
                features.append({
                    "feature_type": "hole_blind",
                    "diameter": step_d,
                    "height": cbore_depth,
                    "position": [pos[0], pos[1], round(plate_h - cbore_depth, 2)],
                })

            description = (
                f"Plate {plate_l}x{plate_w}x{plate_h}mm with {len(corner_positions)} counterbores: "
                f"clearance D{clearance_d}mm through, stepped D{step_d}mm x {step_depth}mm deep, "
                f"offset {offset_val}mm from edges"
            )

        # ── Boss detection ──
        elif "boss" in text:
            boss_d = _extract_number(text, "boss", 0)
            if boss_d == 0:
                # Try "cylindrical boss of diameter 60"
                boss_match = re.search(r'boss\s*(?:of\s*)?(?:diameter\s*)?(\d+\.?\d*)', text)
                if boss_match:
                    boss_d = float(boss_match.group(1))
                else:
                    boss_d = 60
            boss_h = 50.0
            # Look for boss height
            boss_h_match = re.search(r'boss.*?(?:height|tall|high)\s*(\d+\.?\d*)', text)
            if boss_h_match:
                boss_h = float(boss_h_match.group(1))
            features.append({
                "feature_type": "boss_cylinder",
                "diameter": boss_d, "height": boss_h,
                "position": [0, 0, plate_h],
            })

        # Extract concentric/center hole through boss (only if not counterbore mode)
        if not has_counterbore and "hole" in text and ("concentric" in text or "inside" in text or ("through" in text and "boss" in text)):
            hole_match = re.search(r'(?:concentric|inside|through)\s*(?:the\s*)?(?:boss\s*)?.*?(?:hole|bore)\s*(?:of\s*)?(?:diameter\s*)?(\d+\.?\d*)', text)
            if not hole_match:
                hole_match = re.search(r'(?:hole|bore)\s*(?:of\s*)?(?:diameter\s*)?(\d+\.?\d*)', text)
            if hole_match:
                hole_d = float(hole_match.group(1))
            else:
                hole_d = 30
            # Through the entire part = plate_h + boss_h
            boss_h = features[0]["height"] if features else 50
            features.append({
                "feature_type": "hole_through",
                "diameter": hole_d, "height": plate_h + boss_h,
                "position": [0, 0, 0],
            })

        # Extract mounting holes at corners (only if not counterbore mode)
        if not has_counterbore:
            mount_match = re.search(r'(\d+)\s*(?:mounting|corner)?\s*holes?\s*(?:of\s*)?(?:diameter\s*)?(\d+\.?\d*)', text)
            if mount_match:
                n_mount = int(mount_match.group(1))
                mount_d = float(mount_match.group(2))
            elif "mount" in text:
                n_mount = 4
                mount_d = _extract_number(text, "mount", 10)
            else:
                n_mount = 0
                mount_d = 10

            offset_val = _extract_number(text, "offset", 15)

            if n_mount == 4:
                # 4 corner holes
                cx = plate_l / 2 - offset_val
                cy = plate_w / 2 - offset_val
                for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
                    features.append({
                        "feature_type": "hole_through",
                        "diameter": mount_d, "height": plate_h,
                        "position": [sx * cx, sy * cy, 0],
                    })
            elif n_mount > 0:
                # Distribute evenly along a rectangle
                import math
                for i in range(n_mount):
                    angle = 2 * math.pi * i / n_mount
                    cx = (plate_l / 2 - offset_val) * math.cos(angle)
                    cy = (plate_w / 2 - offset_val) * math.sin(angle)
                    features.append({
                        "feature_type": "hole_through",
                        "diameter": mount_d, "height": plate_h,
                        "position": [round(cx, 2), round(cy, 2), 0],
                    })

        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": plate_l, "base_width": plate_w, "base_height": plate_h,
            "features": features,
        })

    # ─── Mechanical parts ─────────────────────────────────────────

    elif "shaft" in text and ("step" in text or "section" in text or "," in text or "then" in text):
        steps = _extract_stepped_shaft(text)
        if not steps:
            # Try extracting "diameter X length Y" pairs
            pair_pattern = r'(?:diameter|dia|d)\s*(\d+\.?\d*)\s*(?:mm)?\s*(?:and|,)?\s*(?:length|len|l)\s*(\d+\.?\d*)'
            pair_matches = re.findall(pair_pattern, text)
            if pair_matches:
                steps = [{"diameter": float(d), "length": float(l)} for d, l in pair_matches]
            else:
                numbers = re.findall(r'(\d+\.?\d*)', text)
                nums = [float(n) for n in numbers]
                steps = []
                for i in range(0, len(nums) - 1, 2):
                    steps.append({"diameter": nums[i], "length": nums[i + 1]})
        if not steps:
            steps = [{"diameter": 50, "length": 100}, {"diameter": 30, "length": 80}]

        # Extract through-hole / bore
        center_hole = None
        if "through hole" in text or "through-hole" in text:
            center_hole = _extract_number(text, "through.?hole", 0)
            if center_hole == 0:
                # Try "hole of diameter X" or "hole diameter X"
                hole_match = re.search(r'(?:through\s*-?\s*hole|bore)\s*(?:of\s*)?(?:diameter\s*)?(\d+\.?\d*)', text)
                if hole_match:
                    center_hole = float(hole_match.group(1))
        elif "hole" in text or "bore" in text:
            center_hole = _extract_number(text, "hole", 0) or _extract_number(text, "bore", 0)
            if center_hole == 0:
                hole_match = re.search(r'(?:hole|bore)\s*(?:of\s*)?(?:diameter\s*)?(\d+\.?\d*)', text)
                if hole_match:
                    center_hole = float(hole_match.group(1))

        # Extract fillet radius
        fillet_radius = None
        if "fillet" in text:
            fillet_radius = _extract_number(text, "fillet", 0)
            if fillet_radius == 0:
                fillet_match = re.search(r'fillet\s*(?:of\s*)?(?:radius\s*)?(\d+\.?\d*)', text)
                if fillet_match:
                    fillet_radius = float(fillet_match.group(1))

        op: dict = {"type": "create_shaft", "steps": steps}
        if center_hole and center_hole > 0:
            op["center_hole_diameter"] = center_hole
        if fillet_radius and fillet_radius > 0:
            op["fillet_radius"] = fillet_radius
        operations.append(op)

    elif "flange" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 200)
        iid = _extract_number(text, "inner", 0) or _extract_number(text, "id", 80)
        thickness = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 20)
        pcd = _extract_number(text, "pcd", 0) or _extract_number(text, "bolt_circle", 0) or od * 0.8
        bolt_d = _extract_number(text, "bolt_hole", 0) or _extract_number(text, "bolt", 12)
        num_bolts = int(_extract_number(text, "bolts", 0) or _extract_number(text, "holes", 6))
        operations.append({
            "type": "create_flange",
            "outer_diameter": od, "inner_diameter": iid, "thickness": thickness,
            "bolt_circle_diameter": pcd, "bolt_hole_diameter": bolt_d, "num_bolts": num_bolts,
        })

    elif "gear" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 100)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "inner", 25)
        fw = _extract_number(text, "face", 0) or _extract_number(text, "width", 20)
        teeth = int(_extract_number(text, "teeth", 24))
        operations.append({
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore, "face_width": fw, "num_teeth": teeth,
        })

    elif "pipe" in text or "tube" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 50)
        iid = _extract_number(text, "inner", 0) or _extract_number(text, "id", 30)
        length = _extract_number(text, "length", 0) or _extract_number(text, "long", 100)
        operations.append({
            "type": "create_pipe",
            "outer_diameter": od, "inner_diameter": iid, "length": length,
        })

    elif "washer" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 20)
        iid = _extract_number(text, "inner", 0) or _extract_number(text, "id", 10)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 2)
        operations.append({
            "type": "create_washer",
            "outer_diameter": od, "inner_diameter": iid, "thickness": t,
        })

    elif "l-bracket" in text or "l bracket" in text or "angle bracket" in text:
        a1 = _extract_number(text, "arm1", 0) or _extract_number(text, "length", 80)
        a2 = _extract_number(text, "arm2", 0) or _extract_number(text, "height", 60)
        w = _extract_number(text, "width", 40)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 5)
        hd = _extract_number(text, "hole", 0)
        op_data: dict = {
            "type": "create_l_bracket",
            "arm1_length": a1, "arm2_length": a2, "width": w, "thickness": t,
        }
        if hd > 0:
            op_data["hole_diameter"] = hd
        operations.append(op_data)

    elif "bearing" in text and "housing" in text:
        bore = _extract_number(text, "bore", 25)
        ow = _extract_number(text, "width", 80)
        oh = _extract_number(text, "height", 60)
        hl = _extract_number(text, "length", 40)
        operations.append({
            "type": "create_bearing_housing",
            "bore_diameter": bore, "outer_width": ow, "outer_height": oh, "housing_length": hl,
        })

    # ─── 3D Primitives ────────────────────────────────────────────

    elif "cylinder" in text or ("shaft" in text and "step" not in text):
        radius = _extract_number(text, "radius", 0)
        if radius == 0:
            diameter = _extract_number(text, "diameter", 0)
            radius = diameter / 2 if diameter > 0 else 20.0
        height = _extract_number(text, "height", 0) or _extract_number(text, "length", 100.0)
        operations.append({"type": "create_cylinder", "radius": radius, "height": height})

        if "hole" in text or "bore" in text or "hollow" in text:
            hole_r = _extract_number(text, "hole", 0) or _extract_number(text, "bore", radius * 0.3)
            if hole_r > 0:
                operations.append({
                    "type": "boolean_subtract", "tool_type": "cylinder",
                    "radius": hole_r / 2 if hole_r > radius else hole_r,
                    "height": height, "offset": [0, 0, 0],
                })

    elif "box" in text or "cube" in text:
        if dims and len(dims) == 3:
            operations.append({"type": "create_box", "length": dims[0], "width": dims[1], "height": dims[2]})
        elif "cube" in text:
            side = _extract_number(text, "side", 50.0)
            operations.append({"type": "create_box", "length": side, "width": side, "height": side})
        else:
            operations.append({"type": "create_box", "length": 50, "width": 30, "height": 20})

    elif "sphere" in text or "ball" in text:
        radius = _extract_number(text, "radius", 0)
        if radius == 0:
            diameter = _extract_number(text, "diameter", 0)
            radius = diameter / 2 if diameter > 0 else 25.0
        operations.append({"type": "create_sphere", "radius": radius})

    elif "cone" in text:
        base_r = _extract_number(text, "radius", 20.0)
        height = _extract_number(text, "height", 50.0)
        top_r = _extract_number(text, "top", 0.0)
        operations.append({"type": "create_cone", "base_radius": base_r, "top_radius": top_r, "height": height})

    elif "torus" in text or "donut" in text or "ring" in text:
        major = _extract_number(text, "major", 30.0)
        minor = _extract_number(text, "minor", 10.0)
        operations.append({"type": "create_torus", "major_radius": major, "minor_radius": minor})

    # ─── 2D Sketches + optional extrude ───────────────────────────

    elif "hexagon" in text:
        radius = _extract_number(text, "radius", 20.0)
        operations.append({"type": "sketch_polygon", "sides": 6, "radius": radius, "center": [0, 0]})
        if "extrude" in text:
            h = _extract_number(text, "height", 0) or _extract_number(text, "extrude", 30.0)
            operations.append({"type": "extrude", "height": h})

    elif "polygon" in text:
        sides = int(_extract_number(text, "sides", 6))
        radius = _extract_number(text, "radius", 20.0)
        operations.append({"type": "sketch_polygon", "sides": sides, "radius": radius, "center": [0, 0]})
        if "extrude" in text:
            h = _extract_number(text, "height", 0) or _extract_number(text, "extrude", 30.0)
            operations.append({"type": "extrude", "height": h})

    elif "ellipse" in text or "oval" in text:
        a = _extract_number(text, "major", 0) or _extract_number(text, "width", 40.0) / 2
        b = _extract_number(text, "minor", 0) or _extract_number(text, "height", 25.0) / 2
        operations.append({"type": "sketch_ellipse", "semi_major": a, "semi_minor": b, "center": [0, 0]})

    elif "triangle" in text:
        base = _extract_number(text, "base", 40.0)
        height = _extract_number(text, "height", 30.0)
        operations.append({"type": "sketch_triangle", "base": base, "height": height, "center": [0, 0]})

    elif "rectangle" in text or "rect" in text:
        if dims and len(dims) >= 2:
            operations.append({"type": "sketch_rectangle", "width": dims[0], "height": dims[1], "center": [0, 0]})
        else:
            w = _extract_number(text, "width", 80.0)
            h = _extract_number(text, "height", 40.0)
            operations.append({"type": "sketch_rectangle", "width": w, "height": h, "center": [0, 0]})
        if "extrude" in text:
            eh = _extract_number(text, "extrude", 30.0)
            operations.append({"type": "extrude", "height": eh})

    elif "circle" in text:
        radius = _extract_number(text, "radius", 0)
        if radius == 0:
            diameter = _extract_number(text, "diameter", 0)
            radius = diameter / 2 if diameter > 0 else 25.0
        operations.append({"type": "sketch_circle", "radius": radius, "center": [0, 0]})
        if "extrude" in text:
            h = _extract_number(text, "height", 0) or _extract_number(text, "extrude", 30.0)
            operations.append({"type": "extrude", "height": h})

    # ─── Automotive / Advanced Mechanical (decompose to closest shapes) ──

    elif "piston" in text:
        # Piston = stepped cylinder (crown + skirt) with wrist pin bore
        crown_d = _extract_number(text, "diameter", 0) or _extract_number(text, "bore", 80)
        crown_h = _extract_number(text, "height", 0) or _extract_number(text, "length", 60)
        skirt_d = crown_d * 0.95
        skirt_h = crown_h * 0.6
        pin_d = crown_d * 0.25
        steps = [
            {"diameter": crown_d, "length": round(crown_h * 0.4, 1)},
            {"diameter": round(skirt_d, 1), "length": round(skirt_h, 1)},
        ]
        operations.append({
            "type": "create_shaft",
            "steps": steps,
            "center_hole_diameter": round(pin_d, 1),
        })
        description = f"Piston: crown {crown_d}mm, skirt {skirt_d:.0f}mm, wrist pin bore {pin_d:.0f}mm"

    elif "crankshaft" in text or "crank shaft" in text:
        d = _extract_number(text, "diameter", 0) or _extract_number(text, "journal", 50)
        l = _extract_number(text, "length", 300)
        # Model as multi-step shaft
        journal_d = d
        pin_d = d * 0.8
        seg = l / 5
        steps = [
            {"diameter": journal_d, "length": round(seg, 1)},
            {"diameter": round(pin_d, 1), "length": round(seg * 0.6, 1)},
            {"diameter": journal_d, "length": round(seg, 1)},
            {"diameter": round(pin_d, 1), "length": round(seg * 0.6, 1)},
            {"diameter": journal_d, "length": round(seg, 1)},
        ]
        operations.append({"type": "create_shaft", "steps": steps})
        description = f"Crankshaft approximation: {len(steps)} sections, journal {journal_d}mm"

    elif "camshaft" in text or "cam shaft" in text:
        d = _extract_number(text, "diameter", 30)
        l = _extract_number(text, "length", 250)
        lobes = int(_extract_number(text, "lobes", 0) or _extract_number(text, "cams", 4))
        seg = l / (lobes * 2 + 1)
        steps = []
        for i in range(lobes):
            steps.append({"diameter": d, "length": round(seg, 1)})
            steps.append({"diameter": round(d * 1.4, 1), "length": round(seg * 0.6, 1)})
        steps.append({"diameter": d, "length": round(seg, 1)})
        operations.append({"type": "create_shaft", "steps": steps})
        description = f"Camshaft: {lobes} lobes, base {d}mm, length {l}mm"

    elif "connecting rod" in text or "con rod" in text or "conrod" in text:
        l = _extract_number(text, "length", 150)
        big_end = _extract_number(text, "big", 0) or l * 0.3
        small_end = _extract_number(text, "small", 0) or l * 0.2
        # Model as 3-step shaft: big-end ring, rod, small-end ring
        operations.append({
            "type": "create_shaft",
            "steps": [
                {"diameter": round(big_end, 1), "length": round(big_end * 0.4, 1)},
                {"diameter": round(small_end * 0.6, 1), "length": round(l * 0.6, 1)},
                {"diameter": round(small_end, 1), "length": round(small_end * 0.4, 1)},
            ],
        })
        description = f"Connecting rod: big end {big_end:.0f}mm, length {l}mm, small end {small_end:.0f}mm"

    elif "flywheel" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 300)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "id", 40)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 25)
        bolts = int(_extract_number(text, "bolts", 6))
        bolt_d = _extract_number(text, "bolt", 12)
        pcd = od * 0.75
        operations.append({
            "type": "create_flange",
            "outer_diameter": od, "inner_diameter": bore, "thickness": t,
            "bolt_circle_diameter": round(pcd, 1), "bolt_hole_diameter": bolt_d, "num_bolts": bolts,
        })
        description = f"Flywheel: OD {od}mm, bore {bore}mm, {bolts} bolts"

    elif "pulley" in text or "sheave" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 120)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "id", 20)
        fw = _extract_number(text, "width", 0) or _extract_number(text, "face", 25)
        operations.append({
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore, "face_width": fw, "num_teeth": 0,
        })
        description = f"Pulley: OD {od}mm, bore {bore}mm, width {fw}mm"

    elif "sprocket" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 100)
        bore = _extract_number(text, "bore", 25)
        teeth = int(_extract_number(text, "teeth", 18))
        fw = _extract_number(text, "width", 0) or _extract_number(text, "thick", 10)
        operations.append({
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore, "face_width": fw, "num_teeth": teeth,
        })
        description = f"Sprocket: {teeth} teeth, OD {od}mm, bore {bore}mm"

    elif "coupling" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 80)
        bore = _extract_number(text, "bore", 25)
        l = _extract_number(text, "length", 60)
        operations.append({
            "type": "create_shaft",
            "steps": [
                {"diameter": od, "length": round(l * 0.3, 1)},
                {"diameter": round(od * 0.85, 1), "length": round(l * 0.4, 1)},
                {"diameter": od, "length": round(l * 0.3, 1)},
            ],
            "center_hole_diameter": bore,
        })
        description = f"Coupling: OD {od}mm, bore {bore}mm, length {l}mm"

    elif "spacer" in text or "sleeve" in text or "bushing" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 30)
        iid = _extract_number(text, "inner", 0) or _extract_number(text, "id", 15)
        l = _extract_number(text, "length", 0) or _extract_number(text, "height", 20)
        operations.append({
            "type": "create_pipe",
            "outer_diameter": od, "inner_diameter": iid, "length": l,
        })
        description = f"Spacer/Sleeve: OD {od}mm, ID {iid}mm, length {l}mm"

    elif "hub" in text or "boss" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 60)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "id", 20)
        l = _extract_number(text, "length", 0) or _extract_number(text, "height", 40)
        operations.append({
            "type": "create_pipe",
            "outer_diameter": od, "inner_diameter": bore, "length": l,
        })
        description = f"Hub/Boss: OD {od}mm, bore {bore}mm, length {l}mm"

    elif "spring" in text or "coil" in text:
        major = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 30)
        wire = _extract_number(text, "wire", 0) or _extract_number(text, "minor", major * 0.1)
        operations.append({
            "type": "create_torus",
            "major_radius": major / 2, "minor_radius": wire / 2,
        })
        description = f"Spring (single coil): OD {major}mm, wire {wire}mm"

    elif "gasket" in text or "seal" in text or "o-ring" in text or "oring" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 50)
        iid = _extract_number(text, "inner", 0) or _extract_number(text, "id", 30)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 2)
        operations.append({
            "type": "create_washer",
            "outer_diameter": od, "inner_diameter": iid, "thickness": t,
        })
        description = f"Gasket/Seal: OD {od}mm, ID {iid}mm, thickness {t}mm"

    elif "bracket" in text or "mount" in text:
        a1 = _extract_number(text, "length", 80)
        a2 = _extract_number(text, "height", 60)
        w = _extract_number(text, "width", 40)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 5)
        hd = _extract_number(text, "hole", 0)
        op_data = {
            "type": "create_l_bracket",
            "arm1_length": a1, "arm2_length": a2, "width": w, "thickness": t,
        }
        if hd > 0:
            op_data["hole_diameter"] = hd
        operations.append(op_data)
        description = f"Bracket: {a1}x{a2}mm, width {w}mm, thickness {t}mm"

    elif "disc" in text or "disk" in text or "rotor" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 200)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 15)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "id", 30)
        radius = od / 2
        operations.append({"type": "create_cylinder", "radius": radius, "height": t})
        if bore > 0:
            operations.append({
                "type": "boolean_subtract", "tool_type": "cylinder",
                "radius": bore / 2, "height": t, "offset": [0, 0, 0],
            })
        description = f"Disc/Rotor: OD {od}mm, thickness {t}mm, bore {bore}mm"

    elif "plug" in text or "cap" in text or "end cap" in text:
        d = _extract_number(text, "diameter", 40)
        h = _extract_number(text, "height", 0) or _extract_number(text, "length", 15)
        operations.append({"type": "create_cylinder", "radius": d / 2, "height": h})
        description = f"Plug/Cap: diameter {d}mm, height {h}mm"

    elif "rod" in text or "bar" in text or "pin" in text or "dowel" in text:
        d = _extract_number(text, "diameter", 10)
        l = _extract_number(text, "length", 100)
        operations.append({"type": "create_cylinder", "radius": d / 2, "height": l})
        description = f"Rod/Bar/Pin: diameter {d}mm, length {l}mm"

    elif "nut" in text:
        size = _extract_number(text, "size", 0) or _extract_number(text, "diameter", 20)
        across_flats = size * 1.5 if size < 50 else size
        h = _extract_number(text, "height", 0) or _extract_number(text, "thick", size * 0.8)
        operations.append({"type": "sketch_polygon", "sides": 6, "radius": across_flats / 2, "center": [0, 0]})
        operations.append({"type": "extrude", "height": h})
        description = f"Nut: size {size}mm, height {h}mm"

    elif "bolt" in text or "screw" in text:
        d = _extract_number(text, "diameter", 10)
        l = _extract_number(text, "length", 50)
        head_d = d * 1.6
        head_h = d * 0.65
        steps = [
            {"diameter": round(head_d, 1), "length": round(head_h, 1)},
            {"diameter": d, "length": l},
        ]
        operations.append({"type": "create_shaft", "steps": steps})
        description = f"Bolt/Screw: M{d}mm, length {l}mm"

    elif "stud" in text:
        d = _extract_number(text, "diameter", 10)
        l = _extract_number(text, "length", 80)
        operations.append({"type": "create_cylinder", "radius": d / 2, "height": l})
        description = f"Stud: diameter {d}mm, length {l}mm"

    elif "wheel" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 200)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "id", 30)
        w = _extract_number(text, "width", 40)
        operations.append({
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore, "face_width": w, "num_teeth": 0,
        })
        description = f"Wheel: OD {od}mm, bore {bore}mm, width {w}mm"

    elif "valve" in text:
        head_d = _extract_number(text, "diameter", 0) or _extract_number(text, "head", 35)
        stem_d = _extract_number(text, "stem", head_d * 0.25)
        stem_l = _extract_number(text, "length", 100)
        steps = [
            {"diameter": round(head_d, 1), "length": round(head_d * 0.15, 1)},
            {"diameter": round(stem_d, 1), "length": round(stem_l, 1)},
        ]
        operations.append({"type": "create_shaft", "steps": steps})
        description = f"Valve: head {head_d}mm, stem {stem_d:.0f}mm, length {stem_l}mm"

    elif "nozzle" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 40)
        iid = _extract_number(text, "inner", 0) or _extract_number(text, "id", 20)
        l = _extract_number(text, "length", 60)
        operations.append({
            "type": "create_pipe",
            "outer_diameter": od, "inner_diameter": iid, "length": l,
        })
        description = f"Nozzle: OD {od}mm, ID {iid}mm, length {l}mm"

    # ─── Heavy Equipment / Construction Machinery / Caterpillar ───

    elif "hydraulic cylinder" in text or "hydraulic ram" in text or ("hydraulic" in text and ("cylinder" in text or "ram" in text or "actuator" in text)):
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "diameter", 150)
        rod_d = _extract_number(text, "rod", 0) or round(bore * 0.6, 1)
        stroke = _extract_number(text, "stroke", 0) or _extract_number(text, "length", 1200)
        gland_d = round(bore * 1.2, 1)
        gland_l = round(bore * 0.5, 1)
        piston_l = round(bore * 0.4, 1)
        steps = [
            {"diameter": gland_d, "length": gland_l},
            {"diameter": rod_d, "length": stroke},
            {"diameter": bore, "length": piston_l},
        ]
        operations.append({
            "type": "create_shaft",
            "steps": steps,
            "fillet_radius": 3,
        })
        description = f"Hydraulic cylinder rod assembly: bore {bore}mm, rod {rod_d}mm, stroke {stroke}mm"

    elif "track roller" in text or "bottom roller" in text or "lower roller" in text:
        flange_d = _extract_number(text, "diameter", 0) or _extract_number(text, "flange", 180)
        body_d = round(flange_d * 0.72, 1)
        bore = _extract_number(text, "bore", 0) or round(flange_d * 0.28, 1)
        total_l = _extract_number(text, "length", 0) or _extract_number(text, "width", 200)
        flange_l = round(total_l * 0.125, 1)
        body_l = round(total_l * 0.75, 1)
        steps = [
            {"diameter": flange_d, "length": flange_l},
            {"diameter": body_d, "length": body_l},
            {"diameter": flange_d, "length": flange_l},
        ]
        operations.append({
            "type": "create_shaft",
            "steps": steps,
            "center_hole_diameter": bore,
            "fillet_radius": 5,
        })
        description = f"Track roller: flange {flange_d}mm, body {body_d}mm, bore {bore}mm, length {total_l}mm"

    elif "carrier roller" in text or "top roller" in text or "upper roller" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 135)
        bore = _extract_number(text, "bore", 0) or round(od * 0.3, 1)
        length = _extract_number(text, "length", 0) or _extract_number(text, "width", 160)
        operations.append({
            "type": "create_shaft",
            "steps": [
                {"diameter": round(od * 0.7, 1), "length": round(length * 0.15, 1)},
                {"diameter": od, "length": round(length * 0.7, 1)},
                {"diameter": round(od * 0.7, 1), "length": round(length * 0.15, 1)},
            ],
            "center_hole_diameter": bore,
            "fillet_radius": 3,
        })
        description = f"Carrier roller: OD {od}mm, bore {bore}mm, length {length}mm"

    elif "track link" in text or "chain link" in text:
        pitch = _extract_number(text, "pitch", 0) or _extract_number(text, "length", 200)
        w = _extract_number(text, "width", round(pitch * 0.5, 1))
        h = _extract_number(text, "height", round(pitch * 0.35, 1))
        pin_d = _extract_number(text, "pin", round(pitch * 0.22, 1))
        pin_spacing = round(pitch * 0.7, 1)
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": pitch, "base_width": w, "base_height": h,
            "features": [
                {"feature_type": "hole_through", "diameter": pin_d, "height": w,
                 "position": [round(pin_spacing / 2, 1), 0, round(h / 2, 1)]},
                {"feature_type": "hole_through", "diameter": pin_d, "height": w,
                 "position": [round(-pin_spacing / 2, 1), 0, round(h / 2, 1)]},
            ],
        })
        description = f"Track link: {pitch}mm pitch, {w}mm wide, {h}mm tall, {pin_d}mm pin bores"

    elif "track shoe" in text or "grouser" in text or "track pad" in text:
        shoe_w = _extract_number(text, "width", 500)
        shoe_l = _extract_number(text, "length", 200)
        shoe_t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 30)
        grouser_h = round(shoe_t * 1.5, 1)
        grouser_w = round(shoe_w * 0.06, 1)
        num_grousers = int(_extract_number(text, "grousers", 3))
        features = []
        # Grouser pads on top
        spacing = shoe_w / (num_grousers + 1)
        for i in range(num_grousers):
            x_pos = round(-shoe_w / 2 + spacing * (i + 1), 1)
            features.append({
                "feature_type": "pad_box",
                "length": shoe_l * 0.9, "width": grouser_w, "height": grouser_h,
                "position": [x_pos, 0, shoe_t],
            })
        # Bolt holes for track link attachment
        bolt_d = _extract_number(text, "bolt", 22)
        features.append({"feature_type": "hole_through", "diameter": bolt_d, "height": shoe_t,
                         "position": [round(shoe_w * 0.15, 1), 0, 0]})
        features.append({"feature_type": "hole_through", "diameter": bolt_d, "height": shoe_t,
                         "position": [round(-shoe_w * 0.15, 1), 0, 0]})
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": shoe_w, "base_width": shoe_l, "base_height": shoe_t,
            "features": features,
        })
        description = f"Track shoe: {shoe_w}x{shoe_l}mm, {shoe_t}mm thick, {num_grousers} grousers"

    elif "track pin" in text:
        d = _extract_number(text, "diameter", 50)
        l = _extract_number(text, "length", 300)
        operations.append({"type": "create_cylinder", "radius": d / 2, "height": l})
        description = f"Track pin: {d}mm dia x {l}mm long (hardened)"

    elif "master link" in text:
        pitch = _extract_number(text, "pitch", 200)
        w = round(pitch * 0.5, 1)
        h = round(pitch * 0.35, 1)
        pin_d = round(pitch * 0.22, 1)
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": pitch, "base_width": w, "base_height": h,
            "features": [
                {"feature_type": "hole_through", "diameter": pin_d, "height": w,
                 "position": [round(pitch * 0.35, 1), 0, round(h / 2, 1)]},
                {"feature_type": "hole_through", "diameter": pin_d, "height": w,
                 "position": [round(-pitch * 0.35, 1), 0, round(h / 2, 1)]},
                {"feature_type": "hole_through", "diameter": round(pin_d * 0.6, 1), "height": h,
                 "position": [0, 0, 0]},
            ],
        })
        description = f"Master link: {pitch}mm pitch, split-type, {pin_d}mm pin bores"

    elif "idler" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 600)
        bore = _extract_number(text, "bore", 0) or round(od * 0.12, 1)
        fw = _extract_number(text, "width", 0) or _extract_number(text, "face", round(od * 0.13, 1))
        operations.append({
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore, "face_width": fw, "num_teeth": 0,
        })
        description = f"Track idler: OD {od}mm, bore {bore}mm, face {fw}mm"

    elif ("bucket" in text and ("tooth" in text or "teeth" in text)) or "bucket tooth" in text:
        base_d = _extract_number(text, "base", 0) or _extract_number(text, "width", 100)
        total_l = _extract_number(text, "length", 200)
        tip_d = round(base_d * 0.4, 1)
        mid_d = round(base_d * 0.7, 1)
        seg = round(total_l / 3, 1)
        operations.append({
            "type": "create_shaft",
            "steps": [
                {"diameter": base_d, "length": seg},
                {"diameter": mid_d, "length": seg},
                {"diameter": tip_d, "length": seg},
            ],
            "fillet_radius": 5,
        })
        description = f"Bucket tooth: {base_d}mm base → {tip_d}mm tip, {total_l}mm long"

    elif "cutting edge" in text or "end bit" in text:
        l = _extract_number(text, "length", 2000)
        w = _extract_number(text, "width", 0) or _extract_number(text, "height", 200)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 25)
        bolt_d = _extract_number(text, "bolt", 22)
        n_bolts = int(_extract_number(text, "bolts", 0)) or max(4, int(l / 300))
        features = []
        spacing = l / (n_bolts + 1)
        for i in range(n_bolts):
            x_pos = round(-l / 2 + spacing * (i + 1), 1)
            features.append({
                "feature_type": "hole_through", "diameter": bolt_d, "height": t,
                "position": [x_pos, 0, 0],
            })
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": l, "base_width": w, "base_height": t,
            "features": features,
        })
        description = f"Cutting edge: {l}x{w}x{t}mm, {n_bolts} bolt holes"

    elif "wear plate" in text or "liner plate" in text:
        l = _extract_number(text, "length", 500)
        w = _extract_number(text, "width", 300)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 20)
        operations.append({"type": "create_box", "length": l, "width": w, "height": t})
        description = f"Wear plate: {l}x{w}x{t}mm"

    elif "lip shroud" in text or "adapter" in text:
        w = _extract_number(text, "width", 80)
        l = _extract_number(text, "length", 120)
        h = _extract_number(text, "height", 60)
        pin_d = _extract_number(text, "pin", round(w * 0.25, 1))
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": l, "base_width": w, "base_height": h,
            "features": [
                {"feature_type": "hole_through", "diameter": pin_d, "height": w,
                 "position": [round(-l * 0.25, 1), 0, round(h / 2, 1)]},
            ],
        })
        description = f"Lip shroud/Adapter: {l}x{w}x{h}mm, pin bore {pin_d}mm"

    elif "boom" in text or "stick" in text or "dipper" in text:
        od = _extract_number(text, "outer", 0) or _extract_number(text, "od", 0) or _extract_number(text, "diameter", 300)
        iid = round(od * 0.87, 1)
        l = _extract_number(text, "length", 5000)
        operations.append({
            "type": "create_pipe",
            "outer_diameter": od, "inner_diameter": iid, "length": l,
        })
        description = f"Boom/Stick arm: OD {od}mm, ID {iid}mm (structural tube), length {l}mm"

    elif "ripper" in text and ("shank" in text or "tip" in text):
        w = _extract_number(text, "width", 100)
        h = _extract_number(text, "height", 0) or _extract_number(text, "length", 800)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 60)
        pin_d = _extract_number(text, "pin", round(w * 0.5, 1))
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": t, "base_width": w, "base_height": h,
            "features": [
                {"feature_type": "hole_through", "diameter": pin_d, "height": t,
                 "position": [0, 0, round(h * 0.85, 1)]},
            ],
        })
        description = f"Ripper shank: {w}x{h}x{t}mm, pin bore {pin_d}mm"

    elif "blade" in text or "moldboard" in text:
        l = _extract_number(text, "length", 0) or _extract_number(text, "width", 3000)
        h = _extract_number(text, "height", 1000)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 25)
        operations.append({"type": "create_box", "length": l, "width": t, "height": h})
        description = f"Blade/Moldboard: {l}mm wide x {h}mm tall x {t}mm thick"

    elif "turbo" in text or "turbocharger" in text:
        max_d = _extract_number(text, "diameter", 200)
        total_l = _extract_number(text, "length", 300)
        seg = round(total_l / 3, 1)
        operations.append({
            "type": "create_shaft",
            "steps": [
                {"diameter": round(max_d * 0.9, 1), "length": seg},
                {"diameter": round(max_d * 0.6, 1), "length": seg},
                {"diameter": max_d, "length": seg},
            ],
        })
        description = f"Turbocharger: compressor {max_d * 0.9:.0f}mm, center {max_d * 0.6:.0f}mm, turbine {max_d}mm"

    elif "manifold" in text:
        l = _extract_number(text, "length", 200)
        w = _extract_number(text, "width", 150)
        h = _extract_number(text, "height", 100)
        ports = int(_extract_number(text, "ports", 4))
        port_d = _extract_number(text, "port", 25)
        features = []
        spacing = l / (ports + 1)
        for i in range(ports):
            x_pos = round(-l / 2 + spacing * (i + 1), 1)
            features.append({
                "feature_type": "hole_through", "diameter": port_d, "height": h,
                "position": [x_pos, 0, 0],
            })
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": l, "base_width": w, "base_height": h,
            "features": features,
        })
        description = f"Manifold block: {l}x{w}x{h}mm, {ports} x {port_d}mm ports"

    elif "planetary" in text or "final drive" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 400)
        bore = _extract_number(text, "bore", 0) or round(od * 0.25, 1)
        fw = _extract_number(text, "width", 0) or _extract_number(text, "length", round(od * 0.4, 1))
        teeth = int(_extract_number(text, "teeth", 0)) or 36
        operations.append({
            "type": "create_gear_blank",
            "outer_diameter": od, "bore_diameter": bore, "face_width": fw, "num_teeth": teeth,
        })
        description = f"Planetary/Final drive ring gear: OD {od}mm, {teeth} teeth, bore {bore}mm"

    elif "torque converter" in text:
        od = _extract_number(text, "diameter", 0) or _extract_number(text, "od", 500)
        bore = _extract_number(text, "bore", 0) or round(od * 0.12, 1)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "width", round(od * 0.35, 1))
        bolts = int(_extract_number(text, "bolts", 8))
        bolt_d = _extract_number(text, "bolt", 12)
        pcd = round(od * 0.85, 1)
        operations.append({
            "type": "create_flange",
            "outer_diameter": od, "inner_diameter": bore, "thickness": t,
            "bolt_circle_diameter": pcd, "bolt_hole_diameter": bolt_d, "num_bolts": bolts,
        })
        description = f"Torque converter housing: OD {od}mm, bore {bore}mm, {bolts} bolt pattern"

    elif "quick coupler" in text:
        l = _extract_number(text, "length", 400)
        w = _extract_number(text, "width", 600)
        t = _extract_number(text, "thick", 0) or _extract_number(text, "thickness", 40)
        pin_d = _extract_number(text, "pin", 65)
        features = [
            {"feature_type": "hole_through", "diameter": pin_d, "height": t,
             "position": [round(w * 0.35, 1), 0, 0]},
            {"feature_type": "hole_through", "diameter": pin_d, "height": t,
             "position": [round(-w * 0.35, 1), 0, 0]},
        ]
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": w, "base_width": l, "base_height": t,
            "features": features,
        })
        description = f"Quick coupler plate: {w}x{l}x{t}mm, pin bores {pin_d}mm"

    elif "cylinder head" in text or "engine block" in text:
        l = _extract_number(text, "length", 600)
        w = _extract_number(text, "width", 400)
        h = _extract_number(text, "height", 200)
        cylinders = int(_extract_number(text, "cylinders", 0) or _extract_number(text, "cyl", 6))
        bore_d = _extract_number(text, "bore", 0) or round(min(l, w) * 0.2, 1)
        features = []
        spacing = l / (cylinders + 1)
        for i in range(cylinders):
            x_pos = round(-l / 2 + spacing * (i + 1), 1)
            features.append({
                "feature_type": "hole_blind", "diameter": bore_d, "height": round(h * 0.7, 1),
                "position": [x_pos, 0, h],
            })
        operations.append({
            "type": "create_assembly",
            "base_type": "box",
            "base_length": l, "base_width": w, "base_height": h,
            "features": features,
        })
        part_name = "Cylinder head" if "head" in text else "Engine block"
        description = f"{part_name}: {l}x{w}x{h}mm, {cylinders}-cylinder, bore {bore_d}mm"

    elif "bucket pin" in text or "boom pin" in text or "pivot pin" in text or "king pin" in text:
        d = _extract_number(text, "diameter", 80)
        l = _extract_number(text, "length", 300)
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "hole", 0)
        operations.append({"type": "create_cylinder", "radius": d / 2, "height": l})
        if bore > 0:
            operations.append({
                "type": "boolean_subtract", "tool_type": "cylinder",
                "radius": bore / 2, "height": l, "offset": [0, 0, 0],
            })
        pin_type = "Bucket" if "bucket" in text else "Boom" if "boom" in text else "Pivot" if "pivot" in text else "King"
        description = f"{pin_type} pin: {d}mm dia x {l}mm long" + (f", {bore}mm bore" if bore > 0 else " (solid, hardened)")

    elif "excavator" in text or "bulldozer" in text or "dozer" in text or "loader" in text:
        # When someone just says "excavator" etc., create a representative boom arm
        l = _extract_number(text, "length", 4000)
        od = _extract_number(text, "diameter", 300)
        iid = round(od * 0.87, 1)
        operations.append({
            "type": "create_pipe",
            "outer_diameter": od, "inner_diameter": iid, "length": l,
        })
        machine_type = "Excavator" if "excavator" in text else "Bulldozer" if ("bulldozer" in text or "dozer" in text) else "Loader"
        description = f"{machine_type} boom arm (representative): OD {od}mm, length {l}mm structural tube"

    elif "shaft" in text:
        # Simple shaft (non-stepped)
        d = _extract_number(text, "diameter", 0)
        if d == 0:
            d = _extract_number(text, "radius", 0) * 2
        if d == 0:
            d = 30
        l = _extract_number(text, "length", 0) or _extract_number(text, "height", 100)
        operations.append({"type": "create_cylinder", "radius": d / 2, "height": l})
        bore = _extract_number(text, "bore", 0) or _extract_number(text, "hole", 0)
        if bore > 0:
            operations.append({
                "type": "boolean_subtract", "tool_type": "cylinder",
                "radius": bore / 2, "height": l, "offset": [0, 0, 0],
            })
        description = f"Shaft: diameter {d}mm, length {l}mm" + (f", bore {bore}mm" if bore > 0 else "")

    else:
        # Last resort: try to extract any dimensions and make a cylinder or box
        nums = re.findall(r'(\d+\.?\d*)', text)
        if dims and len(dims) == 3:
            operations.append({"type": "create_box", "length": dims[0], "width": dims[1], "height": dims[2]})
            description = f"Box: {dims[0]}x{dims[1]}x{dims[2]}mm (best guess from: {prompt})"
        elif dims and len(dims) == 2:
            operations.append({"type": "create_cylinder", "radius": dims[0] / 2, "height": dims[1]})
            description = f"Cylinder: dia {dims[0]}mm, height {dims[1]}mm (best guess from: {prompt})"
        elif len(nums) >= 2:
            d, h = float(nums[0]), float(nums[1])
            operations.append({"type": "create_cylinder", "radius": d / 2, "height": h})
            description = f"Cylinder: dia {d}mm, height {h}mm (best guess from: {prompt})"
        elif len(nums) == 1:
            r = float(nums[0])
            operations.append({"type": "create_sphere", "radius": r})
            description = f"Sphere: radius {r}mm (best guess from: {prompt})"
        else:
            raise ValueError(
                f"Could not interpret prompt: '{prompt}'. "
                "Try: cylinder, box, sphere, cone, torus, shaft, flange, gear, pipe, washer, "
                "bracket, bearing housing, piston, crankshaft, bolt, nut, coupling, valve, "
                "pulley, sprocket, disc, rod, plate with boss/holes, etc."
            )

    result = {"operations": operations, "units": "mm", "description": description}
    return json.dumps(result)


# ═══════════════════════════════════════════════════════════════════════════
# Unicode Sanitization (prevents charmap codec errors on Windows)
# ═══════════════════════════════════════════════════════════════════════════

_UNICODE_REPLACEMENTS = {
    "\u2300": "D",        # ⌀ diameter symbol → D
    "\u00d8": "D",        # Ø → D
    "\u00f8": "D",        # ø → D
    "\u00b0": "deg",      # ° → deg
    "\u00b1": "+-",       # ± → +-
    "\u00d7": "x",        # × → x
    "\u2013": "-",        # – en-dash → -
    "\u2014": "--",       # — em-dash → --
    "\u2018": "'",        # ' → '
    "\u2019": "'",        # ' → '
    "\u201c": '"',        # " → "
    "\u201d": '"',        # " → "
    "\u2026": "...",      # … → ...
    "\u03c0": "pi",       # π → pi
}


def _sanitize_text(text: str) -> str:
    """Replace problematic Unicode chars with ASCII equivalents."""
    for char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(char, replacement)
    return text


# ═══════════════════════════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════════════════════════

def interpret_prompt(prompt: str, use_ai: Optional[bool] = None) -> str:
    """
    Convert a natural language prompt to CAD DSL JSON.

    HYBRID ROUTING (production-grade, 4-tier cascade):
      use_ai=True   → Force AI: fine-tuned → OpenAI → Gemini (raises if all fail)
      use_ai=False  → Force rule-based only
      use_ai=None   → AUTO mode (recommended):
                       1. Detect complexity
                       2. Simple → rules (instant, free)
                       3. Complex → fine-tuned → OpenAI → Gemini → rules

    The cascade ensures maximum reliability:
      Fine-tuned (fast, cheap, trained on your DSL)
        → OpenAI base (powerful, general reasoning)
          → Gemini (FREE, good structured output)
            → Rules (always works, no API needed)

    Returns:
        JSON string matching the CADScript schema.
    """
    if use_ai is True:
        # Force AI: try full AI cascade
        result = _try_all_ai_providers(prompt)
        return _sanitize_text(_clean_ai_output(result))

    if use_ai is False:
        return _sanitize_text(interpret_with_rules(prompt))

    # ─── AUTO mode (hybrid) ───────────────────────────────────────
    complexity = detect_complexity(prompt)
    has_any_ai = _has_any_ai_provider()

    if complexity == "simple" or not has_any_ai:
        # Simple prompt or no AI available → use rules
        try:
            return _sanitize_text(interpret_with_rules(prompt))
        except ValueError:
            # Rules couldn't handle it; try AI if available
            if has_any_ai:
                result = _try_all_ai_providers(prompt)
                return _sanitize_text(_clean_ai_output(result))
            raise

    # Complex prompt + AI available → full cascade
    result = _try_all_ai_then_rules(prompt)
    return _sanitize_text(_clean_ai_output(result))


def _has_any_ai_provider() -> bool:
    """Check if any AI provider (OpenAI, Gemini, or fine-tuned) is available."""
    if os.getenv("OPENAI_API_KEY"):
        return True
    if os.getenv("GEMINI_API_KEY"):
        return True
    if _get_finetuned_model():
        return True
    return False


def _try_all_ai_providers(prompt: str) -> str:
    """Try all AI providers in order: fine-tuned → OpenAI → Gemini."""
    # 1. Fine-tuned model
    ft_model = _get_finetuned_model()
    if ft_model:
        try:
            return interpret_with_finetuned(prompt)
        except (ValueError, EnvironmentError) as e:
            logger.warning(f"Fine-tuned model failed ({e}), trying next provider...")

    # 2. OpenAI base model
    if os.getenv("OPENAI_API_KEY"):
        try:
            return interpret_with_openai(prompt)
        except (EnvironmentError, ValueError) as e:
            logger.warning(f"OpenAI failed ({e}), trying Gemini...")

    # 3. Gemini (free)
    if os.getenv("GEMINI_API_KEY"):
        try:
            from app.ai.gemini_provider import interpret_with_gemini
            return interpret_with_gemini(prompt)
        except (EnvironmentError, ValueError) as e:
            logger.warning(f"Gemini failed ({e})")
            raise

    raise EnvironmentError("No AI provider available. Set OPENAI_API_KEY or GEMINI_API_KEY in .env")


def _try_all_ai_then_rules(prompt: str) -> str:
    """Full cascade: fine-tuned → OpenAI → Gemini → rules."""
    # 1. Fine-tuned
    ft_model = _get_finetuned_model()
    if ft_model:
        try:
            return interpret_with_finetuned(prompt)
        except (ValueError, EnvironmentError) as e:
            logger.warning(f"Fine-tuned model failed ({e}), trying next...")

    # 2. OpenAI
    if os.getenv("OPENAI_API_KEY"):
        try:
            return interpret_with_openai(prompt)
        except (EnvironmentError, ValueError) as e:
            logger.warning(f"OpenAI failed ({e}), trying Gemini...")

    # 3. Gemini (free)
    if os.getenv("GEMINI_API_KEY"):
        try:
            from app.ai.gemini_provider import interpret_with_gemini
            return interpret_with_gemini(prompt)
        except (EnvironmentError, ValueError) as e:
            logger.warning(f"Gemini failed ({e}), falling back to rules...")

    # 4. Rules (always works)
    return interpret_with_rules(prompt)

