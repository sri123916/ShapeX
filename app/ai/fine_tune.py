"""
Fine-Tuning Pipeline — Upload dataset, create fine-tuning job, monitor progress.

Handles the complete lifecycle:
  1. Generate training data (via dataset_generator)
  2. Upload JSONL to OpenAI
  3. Create fine-tuning job
  4. Monitor training progress
  5. Retrieve model ID on completion

Usage:
    from app.ai.fine_tune import FineTuneManager
    mgr = FineTuneManager()
    result = mgr.run_full_pipeline(count=1200)

Requires: OPENAI_API_KEY in .env
"""
import os
import json
import logging
from typing import Optional, Dict, Any
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("shapex.finetune")

# Directory for training data and fine-tune logs
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "training_data")
LOG_PATH = os.path.join(DATA_DIR, "finetune_log.json")


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _load_log() -> dict:
    """Load the fine-tune history log."""
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"jobs": [], "active_model": None}


def _save_log(log: dict):
    _ensure_data_dir()
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=True)


class FineTuneManager:
    """Manages the OpenAI fine-tuning lifecycle for ShapeX."""

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not set. Add it to .env file."
            )
        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key)
        self.base_model = os.getenv("OPENAI_FINETUNE_BASE", "gpt-4o-mini-2024-07-18")

    # ─── Step 1: Generate Dataset ─────────────────────────────────

    def generate_dataset(self, count: int = 1200, seed: int = 42) -> Dict[str, Any]:
        """Generate JSONL training + validation datasets."""
        from app.ai.dataset_generator import generate_dataset, generate_validation_set

        _ensure_data_dir()
        train_path = os.path.join(DATA_DIR, "cad_train.jsonl")
        val_path = os.path.join(DATA_DIR, "cad_val.jsonl")

        train_stats = generate_dataset(train_path, count=count, seed=seed)
        val_stats = generate_validation_set(val_path, count=max(50, count // 10), seed=seed + 57)

        return {
            "training": train_stats,
            "validation": val_stats,
        }

    # ─── Step 2: Upload Files ─────────────────────────────────────

    def upload_file(self, file_path: str) -> str:
        """Upload a JSONL file to OpenAI. Returns file ID."""
        logger.info(f"Uploading {file_path}...")
        with open(file_path, "rb") as f:
            response = self.client.files.create(file=f, purpose="fine-tune")
        file_id = response.id
        logger.info(f"Uploaded: {file_id}")
        return file_id

    # ─── Step 3: Create Fine-Tuning Job ───────────────────────────

    def create_job(
        self,
        train_file_id: str,
        val_file_id: Optional[str] = None,
        suffix: str = "shapex-cad",
        n_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create a fine-tuning job. Returns job info."""
        logger.info(f"Creating fine-tune job on {self.base_model}...")

        hyperparams = {}
        if n_epochs is not None:
            hyperparams["n_epochs"] = n_epochs

        kwargs: Dict[str, Any] = {
            "training_file": train_file_id,
            "model": self.base_model,
            "suffix": suffix,
        }
        if val_file_id:
            kwargs["validation_file"] = val_file_id
        if hyperparams:
            kwargs["hyperparameters"] = hyperparams

        job = self.client.fine_tuning.jobs.create(**kwargs)

        job_info = {
            "job_id": job.id,
            "model": job.model,
            "status": job.status,
            "created_at": datetime.now().isoformat(),
            "train_file": train_file_id,
            "val_file": val_file_id,
            "fine_tuned_model": None,
        }

        # Save to log
        log = _load_log()
        log["jobs"].append(job_info)
        _save_log(log)

        logger.info(f"Job created: {job.id}, status: {job.status}")
        return job_info

    # ─── Step 4: Monitor Progress ─────────────────────────────────

    def check_job(self, job_id: str) -> Dict[str, Any]:
        """Check status of a fine-tuning job."""
        job = self.client.fine_tuning.jobs.retrieve(job_id)

        result = {
            "job_id": job.id,
            "status": job.status,
            "model": job.model,
            "fine_tuned_model": job.fine_tuned_model,
            "created_at": str(job.created_at) if job.created_at else None,
            "finished_at": str(job.finished_at) if job.finished_at else None,
            "trained_tokens": job.trained_tokens,
        }

        # Update log if completed
        if job.status == "succeeded" and job.fine_tuned_model:
            log = _load_log()
            for j in log["jobs"]:
                if j["job_id"] == job_id:
                    j["status"] = "succeeded"
                    j["fine_tuned_model"] = job.fine_tuned_model
                    break
            log["active_model"] = job.fine_tuned_model
            _save_log(log)
            logger.info(f"Fine-tuning completed! Model: {job.fine_tuned_model}")

            # Also update .env automatically
            _update_env_model(job.fine_tuned_model)

        return result

    def list_events(self, job_id: str, limit: int = 20) -> list:
        """Get recent events/logs for a fine-tuning job."""
        events = self.client.fine_tuning.jobs.list_events(
            fine_tuning_job_id=job_id, limit=limit
        )
        return [
            {
                "message": e.message,
                "created_at": str(e.created_at) if e.created_at else None,
                "level": e.level,
            }
            for e in events.data
        ]

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a running fine-tuning job."""
        job = self.client.fine_tuning.jobs.cancel(job_id)
        log = _load_log()
        for j in log["jobs"]:
            if j["job_id"] == job_id:
                j["status"] = "cancelled"
                break
        _save_log(log)
        return {"job_id": job.id, "status": job.status}

    # ─── Step 5: Full Pipeline ────────────────────────────────────

    def run_full_pipeline(
        self,
        count: int = 1200,
        suffix: str = "shapex-cad",
        n_epochs: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Run the complete fine-tuning pipeline:
          1. Generate dataset
          2. Upload to OpenAI
          3. Create fine-tuning job

        Returns job info (training is async — use check_job() to monitor).
        """
        # Step 1: Generate
        logger.info("Step 1/3: Generating dataset...")
        ds = self.generate_dataset(count=count, seed=seed)

        # Step 2: Upload
        logger.info("Step 2/3: Uploading files...")
        train_file_id = self.upload_file(ds["training"]["path"])
        val_file_id = self.upload_file(ds["validation"]["path"])

        # Step 3: Create job
        logger.info("Step 3/3: Creating fine-tuning job...")
        job_info = self.create_job(
            train_file_id=train_file_id,
            val_file_id=val_file_id,
            suffix=suffix,
            n_epochs=n_epochs,
        )

        return {
            "dataset": ds,
            "train_file_id": train_file_id,
            "val_file_id": val_file_id,
            "job": job_info,
            "next_step": f"Monitor with: GET /api/finetune/jobs/{job_info['job_id']}",
        }

    # ─── Utility ──────────────────────────────────────────────────

    def get_active_model(self) -> Optional[str]:
        """Get the currently active fine-tuned model ID."""
        # First check env
        ft_model = os.getenv("OPENAI_FINETUNE_MODEL")
        if ft_model:
            return ft_model
        # Then check log
        log = _load_log()
        return log.get("active_model")

    def get_history(self) -> Dict[str, Any]:
        """Get all fine-tune job history."""
        log = _load_log()
        return {
            "active_model": log.get("active_model"),
            "jobs": log.get("jobs", []),
        }


def _update_env_model(model_id: str):
    """Write the fine-tuned model ID into .env for automatic use."""
    env_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env"
    )
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as f:
        content = f.read()

    key = "OPENAI_FINETUNE_MODEL"
    line = f"{key}={model_id}"

    if key in content:
        # Replace existing line
        import re
        content = re.sub(rf"^{key}=.*$", line, content, flags=re.MULTILINE)
    else:
        # Append
        content = content.rstrip() + f"\n\n# Fine-tuned model (auto-set after training)\n{line}\n"

    with open(env_path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"Updated .env: {key}={model_id}")

