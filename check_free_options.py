"""Check ALL available models and find free/cheap fine-tuning options."""
import os, sys
from dotenv import load_dotenv
load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from openai import OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("=" * 70)
print("Finding Fine-Tunable Models on Your Account")
print("=" * 70)

# OpenAI models known to support fine-tuning (as of 2026)
KNOWN_FINETUNE_MODELS = [
    "gpt-4o-mini-2024-07-18",
    "gpt-4o-2024-08-06",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-nano-2025-04-14",
    "gpt-4.1-2025-04-14",
    "gpt-3.5-turbo-0125",
    "gpt-3.5-turbo-1106",
    "gpt-3.5-turbo-0613",
]

print("\nTesting which models accept fine-tuning jobs...")
print("(This tries to create a job with each model — will fail on quota but tells us if the model is valid)\n")

for model_id in KNOWN_FINETUNE_MODELS:
    try:
        job = client.fine_tuning.jobs.create(
            training_file="file-Mt2yoJifqpnjD9ZVENttNR",
            model=model_id,
            suffix="test",
        )
        # If we get here, it actually worked!
        print(f"  {model_id:40s} -> CREATED! Job: {job.id}")
        # Cancel it immediately since this was a test
        client.fine_tuning.jobs.cancel(job.id)
        print(f"  {'':40s}    (cancelled test job)")
    except Exception as e:
        err = str(e)
        if "exceeded_quota" in err or "billing" in err.lower() or "quota" in err.lower():
            print(f"  {model_id:40s} -> AVAILABLE (blocked by quota)")
        elif "not available" in err or "does not exist" in err:
            print(f"  {model_id:40s} -> NOT AVAILABLE for fine-tuning")
        elif "not found" in err.lower():
            print(f"  {model_id:40s} -> MODEL NOT FOUND")
        else:
            print(f"  {model_id:40s} -> ERROR: {err[:80]}")

print()
print("=" * 70)
print("FREE ALTERNATIVES (No OpenAI billing needed)")
print("=" * 70)
print("""
Your ShapeX app ALREADY works without fine-tuning thanks to the
hybrid 3-tier system:

  1. Fine-tuned model  <- needs billing (blocked)
  2. Base GPT model    <- works if you have API credits for inference
  3. Rule-based engine <- ALWAYS FREE, no API needed

The rule-based engine handles 50+ shape types including:
  cylinders, boxes, shafts, flanges, gears, pipes, washers,
  brackets, assemblies, hydraulic cylinders, track rollers, etc.

FREE OPTIONS TO IMPROVE WITHOUT PAYING:

  Option A: USE THE APP AS-IS (rule engine is very capable)
    - Simple prompts -> rules (instant, free)
    - Already covers all 25+ CAD operations
    - No API key needed at all

  Option B: USE FREE-TIER API CREDITS FOR INFERENCE ONLY
    - New OpenAI accounts get $5 free credits
    - That's enough for ~1000+ prompt interpretations
    - NOT enough for fine-tuning ($8-10 needed)
    - The base GPT-4o model works great without fine-tuning

  Option C: USE A FREE LOCAL LLM (no OpenAI at all)
    - Ollama (free, local): https://ollama.ai
    - Run models like Llama 3, Mistral, Qwen locally
    - Would need code changes to integrate
    - I can implement this if you want

  Option D: USE GOOGLE GEMINI FREE TIER
    - Google AI Studio: https://aistudio.google.com
    - Free tier: 60 requests/minute
    - Gemini 2.5 Flash is free
    - I can add Gemini as a fallback provider

  Option E: USE GROQ FREE TIER
    - Groq Cloud: https://console.groq.com
    - Free tier available
    - Very fast inference (LPU hardware)
    - Supports Llama 3, Mixtral
    - I can add Groq as a provider

COST TO UNLOCK FINE-TUNING:
  - Add $10 at https://platform.openai.com/settings/organization/billing
  - Then run: python retry_finetune.py
  - Training cost: ~$8.64 for 1200 samples
""")

