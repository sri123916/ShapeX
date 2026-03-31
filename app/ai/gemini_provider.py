"""
Google Gemini Provider — Free AI integration for ShapeX.

Uses Gemini 2.5 Flash (free tier: 60 req/min, 1500 req/day).
Converts natural language → CAD DSL JSON, same as OpenAI provider.

Setup:
  1. Go to https://aistudio.google.com/apikey
  2. Create an API key (free, no billing required)
  3. Add to .env: GEMINI_API_KEY=your-key-here

Usage:
  from app.ai.gemini_provider import interpret_with_gemini
  result = interpret_with_gemini("Create a cylinder 40mm dia 100mm")
"""
import json
import os
import logging
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("shapex.gemini")


# ═══════════════════════════════════════════════════════════════════════════
# System prompt (same CAD DSL spec as OpenAI — reused from interpreter)
# ═══════════════════════════════════════════════════════════════════════════

def _get_system_prompt() -> str:
    """Import the shared system prompt from the interpreter module."""
    try:
        from app.ai.interpreter import SYSTEM_PROMPT
        return SYSTEM_PROMPT
    except ImportError:
        # Fallback compact prompt
        return (
            "You are a mechanical CAD assistant. Convert the user's natural language "
            "description into a strict JSON CAD DSL. Output ONLY valid JSON with an "
            "'operations' array, optional 'units' (default 'mm'), and 'description'. "
            "Supported types: sketch_circle, sketch_rectangle, sketch_polygon, "
            "sketch_ellipse, sketch_triangle, extrude, revolve, chamfer, fillet, "
            "create_cylinder, create_box, create_sphere, create_cone, create_torus, "
            "boolean_subtract, create_shaft, create_flange, create_gear_blank, "
            "create_assembly, create_pipe, create_l_bracket, create_washer, "
            "create_bearing_housing. Convert diameters to radii. Use mm. "
            "Output ONLY valid JSON, no markdown, no explanation."
        )


# ═══════════════════════════════════════════════════════════════════════════
# Gemini Integration
# ═══════════════════════════════════════════════════════════════════════════

def is_gemini_available() -> bool:
    """Check if Gemini API key is configured."""
    key = os.getenv("GEMINI_API_KEY", "")
    return bool(key and len(key) > 5)


def get_gemini_model() -> Optional[str]:
    """Get the configured Gemini model name."""
    if not is_gemini_available():
        return None
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def check_gemini_status() -> dict:
    """Check Gemini availability and return status info."""
    key = os.getenv("GEMINI_API_KEY", "")
    has_key = bool(key and len(key) > 5)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    status = {
        "available": False,
        "has_key": has_key,
        "model": model if has_key else None,
        "error": None,
    }

    if not has_key:
        status["error"] = "GEMINI_API_KEY not set. Get free key: https://aistudio.google.com/apikey"
        return status

    # Quick connectivity check
    try:
        from google import genai
        client = genai.Client(api_key=key)
        # Try listing models as a connectivity test
        models = client.models.list()
        status["available"] = True
    except Exception as e:
        status["error"] = f"Gemini connection error: {str(e)[:100]}"

    return status


def interpret_with_gemini(prompt: str, max_retries: int = 2) -> str:
    """
    Call Google Gemini to convert a natural language prompt to CAD DSL JSON.

    Features:
      - Uses Gemini 2.5 Flash (free tier)
      - Retry loop with error correction
      - Same validation as OpenAI provider
      - Returns raw JSON string

    Raises:
        EnvironmentError: If no API key
        ValueError: If Gemini returns invalid/unparseable output
    """
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. "
            "Get a free key at https://aistudio.google.com/apikey "
            "and add to .env: GEMINI_API_KEY=your-key"
        )

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)

    system_prompt = _get_system_prompt()

    # Build the full prompt (Gemini uses a single prompt, not chat roles for simple calls)
    full_prompt = (
        f"{system_prompt}\n\n"
        f"User request: {prompt}\n\n"
        f"Return ONLY valid JSON. No markdown fences, no explanation."
    )

    last_error = None
    raw = ""

    # Valid operation types for quick-check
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

    for attempt in range(max_retries + 1):
        try:
            logger.info(f"Gemini call attempt {attempt + 1}/{max_retries + 1}, model={model_name}")

            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=2000,
                    response_mime_type="application/json",
                ),
            )

            raw = response.text
            if raw is None:
                raise ValueError("Gemini returned empty response")

            # Strip markdown fences if present
            text = raw.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                text = "\n".join(lines).strip()

            # Validate JSON
            parsed = json.loads(text)
            if "operations" not in parsed:
                # Maybe Gemini returned a single operation
                if "type" in parsed:
                    parsed = {"operations": [parsed], "units": "mm"}
                else:
                    raise ValueError("Response missing 'operations' key")

            if not isinstance(parsed["operations"], list) or len(parsed["operations"]) == 0:
                raise ValueError("'operations' must be a non-empty list")

            # Quick type check
            for i, op in enumerate(parsed["operations"]):
                if op.get("type") not in valid_types:
                    raise ValueError(
                        f"Operation {i} has invalid type '{op.get('type')}'"
                    )

            logger.info(f"Gemini success on attempt {attempt + 1}")
            return json.dumps(parsed, separators=(",", ":"))

        except json.JSONDecodeError as e:
            last_error = f"Invalid JSON from Gemini: {e}"
        except ValueError as e:
            last_error = str(e)
        except Exception as e:
            error_msg = str(e)
            if "api_key" in error_msg.lower() or "401" in error_msg or "403" in error_msg:
                raise EnvironmentError(f"Gemini authentication failed: {error_msg}")
            if "429" in error_msg or "quota" in error_msg.lower() or "rate" in error_msg.lower():
                raise EnvironmentError(f"Gemini rate limit exceeded: {error_msg}")
            last_error = error_msg

        # Error correction: retry with the error feedback
        if attempt < max_retries:
            logger.warning(f"Gemini attempt {attempt + 1} failed: {last_error}. Retrying...")
            full_prompt = (
                f"{system_prompt}\n\n"
                f"User request: {prompt}\n\n"
                f"Your previous response had an error: {last_error}\n"
                f"Fix it and return ONLY valid JSON. No markdown, no explanation."
            )

    raise ValueError(f"Gemini failed after {max_retries + 1} attempts. Last error: {last_error}")

