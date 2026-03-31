"""Upload already-generated dataset to OpenAI and start fine-tuning."""
import sys
import os
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault("PYTHONUTF8", "1")
sys.path.insert(0, os.path.dirname(__file__))

import json

print("=" * 70)
print("ShapeX Fine-Tuning — Upload & Train")
print("=" * 70)

# Verify dataset exists
train_path = "training_data/cad_train.jsonl"
val_path = "training_data/cad_val.jsonl"

if not os.path.exists(train_path):
    print(f"ERROR: {train_path} not found. Run run_finetune.py first.")
    sys.exit(1)

train_size = os.path.getsize(train_path) / 1024
val_size = os.path.getsize(val_path) / 1024
print(f"\nDataset files:")
print(f"  Training:   {train_path} ({train_size:.1f}KB)")
print(f"  Validation: {val_path} ({val_size:.1f}KB)")

# Count lines
with open(train_path, "r", encoding="utf-8") as f:
    train_count = sum(1 for _ in f)
with open(val_path, "r", encoding="utf-8") as f:
    val_count = sum(1 for _ in f)
print(f"  Training samples:   {train_count}")
print(f"  Validation samples: {val_count}")

# Check API key
api_key = os.getenv("OPENAI_API_KEY", "")
if not api_key or len(api_key) < 10:
    print("\nERROR: OPENAI_API_KEY not set in .env")
    sys.exit(1)
print(f"\nAPI Key: {api_key[:8]}...{api_key[-4:]}")

# Upload + Fine-tune
try:
    from app.ai.fine_tune import FineTuneManager
    mgr = FineTuneManager()
    print(f"Base model: {mgr.base_model}")

    print("\n[1/3] Uploading training file...")
    train_file_id = mgr.upload_file(train_path)
    print(f"  OK: {train_file_id}")

    print("\n[2/3] Uploading validation file...")
    val_file_id = mgr.upload_file(val_path)
    print(f"  OK: {val_file_id}")

    print("\n[3/3] Creating fine-tuning job...")
    job_info = mgr.create_job(
        train_file_id=train_file_id,
        val_file_id=val_file_id,
        suffix="shapex-cad",
    )
    print(f"  Job ID:  {job_info['job_id']}")
    print(f"  Status:  {job_info['status']}")
    print(f"  Model:   {job_info['model']}")

    print("\n" + "=" * 70)
    print("FINE-TUNING JOB SUBMITTED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\nJob ID: {job_info['job_id']}")
    print(f"\nTraining typically takes 15-45 minutes.")
    print(f"Once complete, the fine-tuned model ID is auto-saved to .env")
    print(f"\nTo check status, run:")
    print(f"  python -c \"from dotenv import load_dotenv; load_dotenv(); from app.ai.fine_tune import FineTuneManager; m=FineTuneManager(); print(m.check_job('{job_info['job_id']}'))\"")
    print(f"\nOr via API (start server first):")
    print(f"  GET http://127.0.0.1:8080/api/finetune/jobs/{job_info['job_id']}")

except Exception as e:
    print(f"\nERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

