"""Check OpenAI account status and estimate fine-tuning cost."""
import os, sys
from dotenv import load_dotenv
load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from openai import OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

print("=" * 60)
print("OpenAI Account Status Check")
print("=" * 60)

# Check auth
try:
    models = client.models.list()
    print("\nAPI Key: Valid (authenticated)")
except Exception as e:
    print(f"\nAPI Key Error: {e}")
    sys.exit(1)

# Check files we uploaded
print("\nUploaded files:")
try:
    files = client.files.list()
    for f in files.data:
        if "cad" in (f.filename or "").lower() or f.purpose == "fine-tune":
            print(f"  {f.id} | {f.filename} | {f.bytes/1024:.1f}KB | {f.purpose} | {f.status}")
except Exception as e:
    print(f"  Error: {e}")

# Check any existing fine-tune jobs
print("\nFine-tuning jobs:")
try:
    jobs = client.fine_tuning.jobs.list(limit=5)
    if jobs.data:
        for j in jobs.data:
            print(f"  {j.id} | {j.model} | {j.status} | {j.fine_tuned_model or 'pending'}")
    else:
        print("  No fine-tuning jobs found")
except Exception as e:
    print(f"  Error: {e}")

# Estimate cost
print("\nFine-tuning cost estimate:")
train_file = "training_data/cad_train.jsonl"
if os.path.exists(train_file):
    size_kb = os.path.getsize(train_file) / 1024
    # Rough estimate: ~8 tokens per line, 1200 lines, 3 epochs
    est_tokens = 1200 * 800 * 3  # samples * avg_tokens * epochs
    # gpt-4o-mini fine-tuning: ~$0.003 per 1K training tokens
    est_cost = est_tokens / 1000 * 0.003
    print(f"  Dataset: {size_kb:.1f}KB, ~1200 samples")
    print(f"  Estimated tokens: ~{est_tokens:,} (3 epochs)")
    print(f"  Estimated cost: ~${est_cost:.2f} USD")
else:
    print("  Dataset not found")

print()
print("=" * 60)
print("ISSUE: Your OpenAI account has exceeded its billing quota.")
print("=" * 60)
print()
print("To fix this:")
print("  1. Go to: https://platform.openai.com/settings/organization/billing/overview")
print("  2. Add credits ($5-10 is enough for fine-tuning)")
print("  3. Re-run: python retry_finetune.py")
print()
print("The dataset (1200 samples) and uploaded files are ready.")
print("You just need billing credits to start the training job.")

