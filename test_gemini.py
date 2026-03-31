"""Test Gemini integration into ShapeX."""
import os, sys
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault("PYTHONUTF8", "1")
sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("ShapeX Gemini Integration Test")
print("=" * 60)

# Test 1: Import
print("\n[1] Testing imports...")
from app.ai.gemini_provider import (
    is_gemini_available, get_gemini_model,
    check_gemini_status, interpret_with_gemini,
)
print("  All imports OK")

# Test 2: Status check
print("\n[2] Checking Gemini status...")
status = check_gemini_status()
print(f"  Available: {status['available']}")
print(f"  Has key: {status['has_key']}")
print(f"  Model: {status.get('model')}")
if status.get("error"):
    print(f"  Error: {status['error']}")

# Test 3: Hybrid interpreter includes Gemini
print("\n[3] Testing hybrid interpreter with Gemini in cascade...")
from app.ai.interpreter import interpret_prompt, _has_any_ai_provider
has_ai = _has_any_ai_provider()
print(f"  Any AI provider available: {has_ai}")

# Test with rules (always works)
result = interpret_prompt("Create a cylinder diameter 40mm height 100mm", use_ai=False)
import json
dsl = json.loads(result)
assert dsl["operations"][0]["type"] == "create_cylinder"
print("  Rule-based fallback: OK")

# Test 4: AI status endpoint
print("\n[4] Testing ai-status endpoint...")
from main import app
from fastapi.testclient import TestClient
client = TestClient(app)
r = client.get("/ai-status")
data = r.json()
print(f"  ai_available: {data['ai_available']}")
print(f"  active_provider: {data.get('active_provider')}")
print(f"  gemini_available: {data.get('gemini_available')}")
print(f"  gemini_model: {data.get('gemini_model')}")

# Test 5: If Gemini key is set, test actual generation
gemini_key = os.getenv("GEMINI_API_KEY", "")
if gemini_key and len(gemini_key) > 5:
    print("\n[5] Testing LIVE Gemini generation...")
    try:
        result = interpret_with_gemini("Create a cylinder with diameter 50mm and height 100mm")
        dsl = json.loads(result)
        print(f"  Gemini response: {result[:200]}")
        assert "operations" in dsl
        assert len(dsl["operations"]) > 0
        print(f"  Operation type: {dsl['operations'][0]['type']}")
        print("  LIVE TEST PASSED!")
    except Exception as e:
        print(f"  Live test error: {type(e).__name__}: {e}")
else:
    print("\n[5] GEMINI_API_KEY not set — skipping live test")
    print("  To enable Gemini:")
    print("  1. Go to https://aistudio.google.com/apikey")
    print("  2. Create a free API key")
    print("  3. Add to .env: GEMINI_API_KEY=your-key-here")
    print("  4. Re-run this test")

print("\n" + "=" * 60)
print("INTEGRATION COMPLETE")
print("=" * 60)
print()
print("Cascade order: Fine-tuned -> OpenAI -> Gemini (FREE) -> Rules")
print()
print("Badge colors in workspace:")
print("  Purple = Fine-tuned model active")
print("  Green  = OpenAI connected")
print("  Blue   = Gemini (free)")
print("  Yellow = Rules only (offline)")

