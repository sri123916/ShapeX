"""Step 1: Generate training dataset, Step 2: Upload + fine-tune."""
import sys
import os

# Load .env FIRST before anything else
from dotenv import load_dotenv
load_dotenv()

os.environ.setdefault("PYTHONUTF8", "1")
sys.path.insert(0, os.path.dirname(__file__))

import json

# ═══════════════════════════════════════════════════════════════════════
# STEP 1: Generate training + validation datasets
# ═══════════════════════════════════════════════════════════════════════

from app.ai.dataset_generator import generate_dataset, generate_validation_set

os.makedirs("training_data", exist_ok=True)

print("=" * 70)
print("STEP 1: Generating Training Dataset")
print("=" * 70)

print("\n[1a] Generating training dataset (1200 samples)...")
train_stats = generate_dataset("training_data/cad_train.jsonl", count=1200, seed=42)
print(f"  File: training_data/cad_train.jsonl")
print(f"  Samples: {train_stats['count']}")
print(f"  Size: {train_stats['file_size_kb']}KB")
print(f"  Plugins used: {train_stats['plugins_used']}")
print(f"  Types: {json.dumps(train_stats['type_distribution'], indent=4)}")
print(f"  Categories: {json.dumps(train_stats['category_distribution'], indent=4)}")
print(f"  Constraints: {train_stats['constraint_stats']['total_constraints']} total")
print(f"  Constraint types: {json.dumps(train_stats['constraint_stats']['constraint_types'], indent=4)}")
print(f"  OCC API calls: {train_stats['occ_stats']['total_api_calls']} ({train_stats['occ_stats']['avg_per_sample']} avg/sample)")

print("\n[1b] Generating validation dataset (120 samples)...")
val_stats = generate_validation_set("training_data/cad_val.jsonl", count=120, seed=99)
print(f"  File: training_data/cad_val.jsonl")
print(f"  Samples: {val_stats['count']}")
print(f"  Size: {val_stats['file_size_kb']}KB")

# Validate a few samples against schema
print("\n[1c] Validating samples against Pydantic schema...")
from app.dsl import CADScript
errors = 0
with open("training_data/cad_train.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        try:
            sample = json.loads(line)
            dsl = json.loads(sample["messages"][2]["content"])
            CADScript(**dsl)
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  VALIDATION ERROR line {i}: {e}")
print(f"  Result: {1200 - errors}/1200 samples pass schema validation")
if errors > 0:
    print(f"  WARNING: {errors} samples failed validation")

print("\n" + "=" * 70)
print("STEP 1 COMPLETE - Datasets generated successfully")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════
# STEP 2: Upload to OpenAI + Start Fine-Tuning
# ═══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 2: Upload to OpenAI + Start Fine-Tuning")
print("=" * 70)

api_key = os.getenv("OPENAI_API_KEY", "")
if not api_key or len(api_key) < 10:
    print("\n  ERROR: OPENAI_API_KEY not set in .env")
    print("  Set your key and re-run this script.")
    sys.exit(1)

try:
    from app.ai.fine_tune import FineTuneManager
    mgr = FineTuneManager()

    print("\n[2a] Uploading training file to OpenAI...")
    train_file_id = mgr.upload_file("training_data/cad_train.jsonl")
    print(f"  Training file ID: {train_file_id}")

    print("\n[2b] Uploading validation file to OpenAI...")
    val_file_id = mgr.upload_file("training_data/cad_val.jsonl")
    print(f"  Validation file ID: {val_file_id}")

    print("\n[2c] Creating fine-tuning job...")
    job_info = mgr.create_job(
        train_file_id=train_file_id,
        val_file_id=val_file_id,
        suffix="shapex-cad",
    )
    print(f"  Job ID: {job_info['job_id']}")
    print(f"  Status: {job_info['status']}")
    print(f"  Base model: {job_info['model']}")

    print("\n" + "=" * 70)
    print("STEP 2 COMPLETE - Fine-tuning job submitted!")
    print("=" * 70)
    print(f"\n  Job ID: {job_info['job_id']}")
    print(f"  Monitor: GET http://127.0.0.1:8080/api/finetune/jobs/{job_info['job_id']}")
    print(f"  Events:  GET http://127.0.0.1:8080/api/finetune/jobs/{job_info['job_id']}/events")
    print(f"\n  Training typically takes 15-45 minutes.")
    print(f"  Once complete, the model ID will be auto-saved to .env")
    print(f"  and the hybrid interpreter will use it automatically.")

    # Quick status check
    print("\n[2d] Initial status check...")
    status = mgr.check_job(job_info["job_id"])
    print(f"  Status: {status['status']}")
    if status.get("fine_tuned_model"):
        print(f"  Model: {status['fine_tuned_model']}")

except Exception as e:
    print(f"\n  ERROR during fine-tuning: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    print("\n  The dataset has been generated successfully.")
    print("  You can manually start fine-tuning later via:")
    print("    POST http://127.0.0.1:8080/api/finetune/start")

