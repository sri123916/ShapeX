"""Retry fine-tuning with already-uploaded files."""
import os, sys
from dotenv import load_dotenv
load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from app.ai.fine_tune import FineTuneManager
mgr = FineTuneManager()
print("Base model:", mgr.base_model)

print("Creating fine-tuning job...")
job = mgr.create_job(
    train_file_id="file-Mt2yoJifqpnjD9ZVENttNR",
    val_file_id="file-X6NRgupT4sRp7CtfmX5TSA",
    suffix="shapex-cad",
)
print("Job ID:", job["job_id"])
print("Status:", job["status"])
print("Model:", job["model"])
print()
print("SUCCESS! Fine-tuning job submitted.")
print("Training typically takes 15-45 minutes.")
print()

# Check initial status
status = mgr.check_job(job["job_id"])
print("Current status:", status["status"])

