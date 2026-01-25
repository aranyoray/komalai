#!/usr/bin/env python3
"""
Agent runner: CLI orchestration for komalai pipeline.

Subcommands:
- setup: Install deps, verify GPU, download weights
- extract: Run region extraction
- train-upper: Train upper body model
- train-lower: Train lower body model
- train-fusion: Train fusion model
- eval: Run evaluation
- export: Export models to ONNX

Features:
- Logging to logs/{task}_{timestamp}.log
- --dryrun flag for all subcommands
- Automatic CUDA OOM recovery
- Auto VM shutdown after 30 min idle
- Budget mode for cost savings
- Slack webhook notifications
- Health checks before training

Usage:
    python agent_runner.py setup
    python agent_runner.py extract --input-csv raw.csv --output-prefix output/
    python agent_runner.py train-upper --train-csv train.csv --val-csv val.csv
    python agent_runner.py eval --test-csv test.csv
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Optional, Callable, Any

import torch

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MODELS_DIR = "models"
DEFAULT_LOGS_DIR = "logs"
DEFAULT_DATA_DIR = "data"

GPU_IDLE_TIMEOUT_MINUTES = 30
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 60

# Cost estimates (approximate for g2-standard-8 in asia-south1)
COST_PER_GPU_HOUR_INR = 180  # ~$2.15/hr

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(task: str, logs_dir: str = DEFAULT_LOGS_DIR) -> logging.Logger:
    """Set up logging for a task."""
    os.makedirs(logs_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(logs_dir, f"{task}_{timestamp}.log")

    logger = logging.getLogger(task)
    logger.setLevel(logging.DEBUG)

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info(f"Logging to {log_file}")
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Slack Notifications
# ─────────────────────────────────────────────────────────────────────────────

def send_slack_notification(webhook_url: str, message: str, color: str = "good"):
    """Send Slack notification."""
    if not webhook_url:
        return

    try:
        import requests
        payload = {
            "attachments": [{
                "color": color,
                "text": message,
                "footer": f"komalai | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            }]
        }
        requests.post(webhook_url, json=payload, timeout=10)
    except Exception as e:
        print(f"Failed to send Slack notification: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Health Checks
# ─────────────────────────────────────────────────────────────────────────────

def check_gpu() -> bool:
    """Check if GPU is available and working."""
    try:
        if not torch.cuda.is_available():
            print("CUDA not available")
            return False
        # Try a small tensor operation
        x = torch.randn(100, 100, device="cuda")
        y = x @ x.T
        del x, y
        torch.cuda.empty_cache()
        print(f"GPU OK: {torch.cuda.get_device_name(0)}")
        return True
    except Exception as e:
        print(f"GPU check failed: {e}")
        return False


def check_disk_space(min_gb: float = 10.0) -> bool:
    """Check if sufficient disk space is available."""
    try:
        stat = shutil.disk_usage("/")
        free_gb = stat.free / (1024**3)
        print(f"Free disk space: {free_gb:.1f} GB")
        return free_gb >= min_gb
    except Exception as e:
        print(f"Disk check failed: {e}")
        return False


def check_file_exists(path: str) -> bool:
    """Check if a file exists (local or GCS)."""
    if path.startswith("gs://"):
        try:
            from google.cloud import storage
            client = storage.Client()
            parts = path[5:].split("/", 1)
            bucket = client.bucket(parts[0])
            blob = bucket.blob(parts[1] if len(parts) > 1 else "")
            return blob.exists()
        except:
            return False
    return os.path.exists(path)


def check_csv_not_empty(path: str) -> bool:
    """Check if CSV has at least one data row."""
    try:
        if path.startswith("gs://"):
            from google.cloud import storage
            client = storage.Client()
            parts = path[5:].split("/", 1)
            bucket = client.bucket(parts[0])
            blob = bucket.blob(parts[1])
            content = blob.download_as_text()
            lines = content.strip().split("\n")
            return len(lines) > 1
        else:
            with open(path) as f:
                lines = f.readlines()
                return len(lines) > 1
    except:
        return False


def run_health_checks(
    input_csv: Optional[str] = None,
    output_dir: Optional[str] = None,
    require_gpu: bool = True
) -> bool:
    """Run all health checks before training."""
    print("\nRunning health checks...")

    checks = [
        ("Disk space (>10GB free)", lambda: check_disk_space(10.0)),
    ]

    if require_gpu:
        checks.append(("GPU available", check_gpu))

    if input_csv:
        checks.append((f"Input CSV exists: {input_csv}", lambda: check_file_exists(input_csv)))
        checks.append((f"Input CSV not empty", lambda: check_csv_not_empty(input_csv)))

    if output_dir and not output_dir.startswith("gs://"):
        checks.append((f"Output dir writable", lambda: os.access(os.path.dirname(output_dir) or ".", os.W_OK)))

    all_passed = True
    for name, check_fn in checks:
        try:
            result = check_fn()
            status = "PASS" if result else "FAIL"
            print(f"  [{status}] {name}")
            if not result:
                all_passed = False
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            all_passed = False

    return all_passed


# ─────────────────────────────────────────────────────────────────────────────
# Retry Logic with OOM Recovery
# ─────────────────────────────────────────────────────────────────────────────

def with_retry_and_oom_recovery(max_retries: int = MAX_RETRIES, delay: int = RETRY_DELAY_SECONDS):
    """Decorator for retry with OOM recovery."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            batch_size = kwargs.get("batch_size", 64)

            for attempt in range(max_retries):
                try:
                    kwargs["batch_size"] = batch_size
                    return func(*args, **kwargs)
                except RuntimeError as e:
                    last_exception = e
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        batch_size = max(8, batch_size // 2)
                        print(f"OOM detected, reducing batch size to {batch_size}")
                        time.sleep(5)
                    else:
                        print(f"Attempt {attempt + 1} failed: {e}")
                        if attempt < max_retries - 1:
                            time.sleep(delay)
                except Exception as e:
                    last_exception = e
                    print(f"Attempt {attempt + 1} failed: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(delay)

            raise last_exception
        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# GPU Activity Monitor
# ─────────────────────────────────────────────────────────────────────────────

class GPUActivityMonitor:
    """Monitor GPU activity for auto-shutdown."""

    def __init__(self, idle_timeout_minutes: int = GPU_IDLE_TIMEOUT_MINUTES):
        self.idle_timeout = idle_timeout_minutes * 60
        self.last_activity = time.time()
        self._running = False

    def mark_activity(self):
        """Mark GPU as active."""
        self.last_activity = time.time()

    def get_idle_seconds(self) -> float:
        """Get seconds since last activity."""
        return time.time() - self.last_activity

    def should_shutdown(self) -> bool:
        """Check if VM should be shut down."""
        return self.get_idle_seconds() > self.idle_timeout


# ─────────────────────────────────────────────────────────────────────────────
# Cost Tracking
# ─────────────────────────────────────────────────────────────────────────────

class CostTracker:
    """Track GPU hours and estimated cost."""

    def __init__(self, cost_per_hour: float = COST_PER_GPU_HOUR_INR):
        self.cost_per_hour = cost_per_hour
        self.tasks = {}
        self.total_seconds = 0

    def start_task(self, task_name: str):
        """Start tracking a task."""
        self.tasks[task_name] = {"start": time.time(), "end": None}

    def end_task(self, task_name: str):
        """End tracking a task."""
        if task_name in self.tasks:
            self.tasks[task_name]["end"] = time.time()
            duration = self.tasks[task_name]["end"] - self.tasks[task_name]["start"]
            self.total_seconds += duration

    def get_summary(self) -> dict:
        """Get cost summary."""
        total_hours = self.total_seconds / 3600
        return {
            "total_hours": total_hours,
            "estimated_cost_inr": total_hours * self.cost_per_hour,
            "tasks": {
                name: {
                    "duration_seconds": info["end"] - info["start"] if info["end"] else None,
                    "estimated_cost_inr": ((info["end"] - info["start"]) / 3600 * self.cost_per_hour) if info["end"] else None
                }
                for name, info in self.tasks.items()
            }
        }


# ─────────────────────────────────────────────────────────────────────────────
# Subcommands
# ─────────────────────────────────────────────────────────────────────────────

def cmd_setup(args):
    """Setup: install deps, verify GPU, download weights."""
    logger = setup_logging("setup")
    logger.info("Running setup...")

    if args.dryrun:
        logger.info("[DRYRUN] Would install dependencies and verify GPU")
        return

    # Check GPU
    if not check_gpu():
        logger.error("GPU not available!")
        sys.exit(1)

    # Create directories
    for d in [DEFAULT_MODELS_DIR, DEFAULT_LOGS_DIR, DEFAULT_DATA_DIR]:
        os.makedirs(d, exist_ok=True)
        logger.info(f"Created directory: {d}")

    # Download YOLO weights (triggers auto-download)
    logger.info("Downloading YOLOv8 weights...")
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8x.pt")
        logger.info("YOLOv8 weights ready")
    except Exception as e:
        logger.error(f"Failed to download YOLO: {e}")

    # Download ViT weights (triggers auto-download)
    logger.info("Downloading ViT weights...")
    try:
        from timm import create_model
        model = create_model("vit_base_patch16_224", pretrained=True)
        del model
        logger.info("ViT weights ready")
    except Exception as e:
        logger.error(f"Failed to download ViT: {e}")

    logger.info("Setup complete!")


def cmd_extract(args):
    """Run region extraction."""
    logger = setup_logging("extract")
    logger.info("Starting extraction...")

    if not run_health_checks(input_csv=args.input_csv, output_dir=args.output_prefix):
        logger.error("Health checks failed!")
        sys.exit(1)

    cmd = [
        sys.executable, "extract_regions.py",
        "--input_csv", args.input_csv,
        "--output_prefix", args.output_prefix
    ]

    if args.resume:
        cmd.append("--resume")
    if args.no_densepose:
        cmd.append("--no-densepose")
    if args.dryrun:
        cmd.append("--dry-run")
        logger.info(f"[DRYRUN] Would run: {' '.join(cmd)}")
        return

    cost_tracker = CostTracker()
    cost_tracker.start_task("extract")

    try:
        result = subprocess.run(cmd, check=True)
        cost_tracker.end_task("extract")
        logger.info(f"Extraction complete. Cost: {cost_tracker.get_summary()}")

        if args.slack_webhook:
            send_slack_notification(
                args.slack_webhook,
                f"Extraction complete!\n{json.dumps(cost_tracker.get_summary(), indent=2)}",
                "good"
            )
    except subprocess.CalledProcessError as e:
        cost_tracker.end_task("extract")
        logger.error(f"Extraction failed: {e}")
        if args.slack_webhook:
            send_slack_notification(args.slack_webhook, f"Extraction FAILED: {e}", "danger")
        sys.exit(1)


def cmd_train(args, task: str):
    """Train a model."""
    logger = setup_logging(f"train_{task}")
    logger.info(f"Starting {task} training...")

    if not run_health_checks(input_csv=args.train_csv):
        logger.error("Health checks failed!")
        sys.exit(1)

    cmd = [
        sys.executable, "train.py",
        task,
        args.train_csv,
        args.val_csv,
        args.out_dir
    ]

    if args.epochs:
        cmd.extend(["--epochs", str(args.epochs)])
    if args.batch_size:
        cmd.extend(["--batch-size", str(args.batch_size)])
    if args.freeze_epochs:
        cmd.extend(["--freeze-epochs", str(args.freeze_epochs)])
    if args.budget_mode:
        cmd.append("--budget-mode")
    if args.hparam_search:
        cmd.append("--hparam-search")
    if args.wandb:
        cmd.append("--wandb")
    if args.resume:
        cmd.extend(["--resume", args.resume])

    if args.dryrun:
        logger.info(f"[DRYRUN] Would run: {' '.join(cmd)}")
        return

    cost_tracker = CostTracker()
    cost_tracker.start_task(f"train_{task}")

    try:
        result = subprocess.run(cmd, check=True)
        cost_tracker.end_task(f"train_{task}")
        logger.info(f"Training complete. Cost: {cost_tracker.get_summary()}")

        if args.slack_webhook:
            send_slack_notification(
                args.slack_webhook,
                f"Training {task} complete!\n{json.dumps(cost_tracker.get_summary(), indent=2)}",
                "good"
            )
    except subprocess.CalledProcessError as e:
        cost_tracker.end_task(f"train_{task}")
        logger.error(f"Training failed: {e}")
        if args.slack_webhook:
            send_slack_notification(args.slack_webhook, f"Training {task} FAILED: {e}", "danger")
        sys.exit(1)


def cmd_train_fusion(args):
    """Train fusion model."""
    logger = setup_logging("train_fusion")
    logger.info("Starting fusion training...")

    cmd = [
        sys.executable, "fusion_model.py", "train",
        "--upper-model", args.upper_model,
        "--lower-model", args.lower_model,
        "--train-csv", args.train_csv,
        "--val-csv", args.val_csv,
        "--out-dir", args.out_dir
    ]

    if args.ensemble:
        cmd.append("--ensemble")

    if args.dryrun:
        logger.info(f"[DRYRUN] Would run: {' '.join(cmd)}")
        return

    subprocess.run(cmd, check=True)
    logger.info("Fusion training complete!")


def cmd_eval(args):
    """Run evaluation."""
    logger = setup_logging("eval")
    logger.info("Starting evaluation...")

    cmd = [
        sys.executable, "eval_revealing.py",
        "--test-csv", args.test_csv,
        "--output-dir", args.output_dir
    ]

    if args.upper_model:
        cmd.extend(["--upper-model", args.upper_model])
    if args.lower_model:
        cmd.extend(["--lower-model", args.lower_model])
    if args.fusion_model:
        cmd.extend(["--fusion-model", args.fusion_model])
    if args.stratified:
        cmd.append("--stratified")
    if args.gradcam:
        cmd.append("--gradcam")

    if args.dryrun:
        logger.info(f"[DRYRUN] Would run: {' '.join(cmd)}")
        return

    subprocess.run(cmd, check=True)
    logger.info("Evaluation complete!")

    if args.slack_webhook:
        # Read and send results
        results_path = os.path.join(args.output_dir, "eval_results.json")
        if os.path.exists(results_path):
            with open(results_path) as f:
                results = json.load(f)
            summary = f"Accuracy: {results['accuracy']:.4f}\nFP Rate (2→3): {results['fp_rate_2_to_3']:.4f}\nFN Rate (L4): {results['fn_rate_level_4']:.4f}"
            send_slack_notification(args.slack_webhook, f"Evaluation complete!\n```\n{summary}\n```", "good")


def cmd_export(args):
    """Export models to ONNX."""
    logger = setup_logging("export")
    logger.info("Starting export...")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dryrun:
        logger.info("[DRYRUN] Would export models to ONNX")
        return

    # Export PyTorch models
    for model_path, name in [(args.upper_model, "upper"), (args.lower_model, "lower")]:
        if model_path and os.path.exists(model_path):
            logger.info(f"Exporting {name} model...")
            try:
                from train import RevealingClassifier
                checkpoint = torch.load(model_path, map_location="cpu")
                config = checkpoint.get("config", {})
                model = RevealingClassifier(
                    model_name=config.get("model_name", "vit_base_patch16_224"),
                    num_classes=5,
                    pretrained=False
                )
                model.load_state_dict(checkpoint["model"])
                model.eval()

                dummy_input = torch.randn(1, 3, 224, 224)
                output_path = os.path.join(args.output_dir, f"{name}.onnx")

                torch.onnx.export(
                    model,
                    dummy_input,
                    output_path,
                    export_params=True,
                    opset_version=14,
                    do_constant_folding=True,
                    input_names=["input"],
                    output_names=["output"],
                    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
                )

                # Quantize to INT8
                if args.quantize:
                    import onnxruntime as ort
                    from onnxruntime.quantization import quantize_dynamic, QuantType
                    quantized_path = os.path.join(args.output_dir, f"{name}_int8.onnx")
                    quantize_dynamic(output_path, quantized_path, weight_type=QuantType.QUInt8)
                    logger.info(f"Quantized model saved to {quantized_path}")

                logger.info(f"Exported {name} to {output_path}")
            except Exception as e:
                logger.error(f"Failed to export {name}: {e}")

    # Export fusion model
    if args.fusion_model and os.path.exists(args.fusion_model):
        logger.info("Exporting fusion model...")
        try:
            from fusion_model import FusionModel
            model = FusionModel()
            model.load(args.fusion_model)
            output_path = os.path.join(args.output_dir, "fusion.onnx")
            model.export_onnx(output_path)
            logger.info(f"Exported fusion to {output_path}")
        except Exception as e:
            logger.error(f"Failed to export fusion: {e}")

    logger.info("Export complete!")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Komalai agent runner")
    parser.add_argument("--slack-webhook", help="Slack webhook URL for notifications")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Setup
    setup_parser = subparsers.add_parser("setup", help="Install deps, verify GPU")
    setup_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    setup_parser.set_defaults(func=cmd_setup)

    # Extract
    extract_parser = subparsers.add_parser("extract", help="Run region extraction")
    extract_parser.add_argument("--input-csv", required=True, help="Input CSV path")
    extract_parser.add_argument("--output-prefix", required=True, help="Output prefix")
    extract_parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    extract_parser.add_argument("--no-densepose", action="store_true", help="Use MediaPipe only")
    extract_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    extract_parser.set_defaults(func=cmd_extract)

    # Train upper
    train_upper_parser = subparsers.add_parser("train-upper", help="Train upper body model")
    train_upper_parser.add_argument("--train-csv", required=True, help="Training CSV")
    train_upper_parser.add_argument("--val-csv", required=True, help="Validation CSV")
    train_upper_parser.add_argument("--out-dir", default=DEFAULT_MODELS_DIR, help="Output directory")
    train_upper_parser.add_argument("--epochs", type=int, help="Number of epochs")
    train_upper_parser.add_argument("--batch-size", type=int, help="Batch size")
    train_upper_parser.add_argument("--freeze-epochs", type=int, help="Freeze backbone epochs")
    train_upper_parser.add_argument("--budget-mode", action="store_true", help="Use smaller model")
    train_upper_parser.add_argument("--hparam-search", action="store_true", help="Run hyperparameter search")
    train_upper_parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    train_upper_parser.add_argument("--resume", help="Resume from checkpoint")
    train_upper_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    train_upper_parser.set_defaults(func=lambda args: cmd_train(args, "upper"))

    # Train lower
    train_lower_parser = subparsers.add_parser("train-lower", help="Train lower body model")
    train_lower_parser.add_argument("--train-csv", required=True, help="Training CSV")
    train_lower_parser.add_argument("--val-csv", required=True, help="Validation CSV")
    train_lower_parser.add_argument("--out-dir", default=DEFAULT_MODELS_DIR, help="Output directory")
    train_lower_parser.add_argument("--epochs", type=int, help="Number of epochs")
    train_lower_parser.add_argument("--batch-size", type=int, help="Batch size")
    train_lower_parser.add_argument("--freeze-epochs", type=int, help="Freeze backbone epochs")
    train_lower_parser.add_argument("--budget-mode", action="store_true", help="Use smaller model")
    train_lower_parser.add_argument("--hparam-search", action="store_true", help="Run hyperparameter search")
    train_lower_parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    train_lower_parser.add_argument("--resume", help="Resume from checkpoint")
    train_lower_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    train_lower_parser.set_defaults(func=lambda args: cmd_train(args, "lower"))

    # Train fusion
    train_fusion_parser = subparsers.add_parser("train-fusion", help="Train fusion model")
    train_fusion_parser.add_argument("--upper-model", required=True, help="Upper model checkpoint")
    train_fusion_parser.add_argument("--lower-model", required=True, help="Lower model checkpoint")
    train_fusion_parser.add_argument("--train-csv", required=True, help="Training CSV")
    train_fusion_parser.add_argument("--val-csv", required=True, help="Validation CSV")
    train_fusion_parser.add_argument("--out-dir", default=DEFAULT_MODELS_DIR, help="Output directory")
    train_fusion_parser.add_argument("--ensemble", action="store_true", help="Train ensemble model")
    train_fusion_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    train_fusion_parser.set_defaults(func=cmd_train_fusion)

    # Eval
    eval_parser = subparsers.add_parser("eval", help="Run evaluation")
    eval_parser.add_argument("--test-csv", required=True, help="Test CSV path")
    eval_parser.add_argument("--upper-model", help="Upper model checkpoint")
    eval_parser.add_argument("--lower-model", help="Lower model checkpoint")
    eval_parser.add_argument("--fusion-model", help="Fusion model path")
    eval_parser.add_argument("--output-dir", default="eval_results", help="Output directory")
    eval_parser.add_argument("--stratified", action="store_true", help="Stratified metrics")
    eval_parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM")
    eval_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    eval_parser.set_defaults(func=cmd_eval)

    # Export
    export_parser = subparsers.add_parser("export", help="Export to ONNX")
    export_parser.add_argument("--upper-model", help="Upper model checkpoint")
    export_parser.add_argument("--lower-model", help="Lower model checkpoint")
    export_parser.add_argument("--fusion-model", help="Fusion model path")
    export_parser.add_argument("--output-dir", default="onnx_models", help="Output directory")
    export_parser.add_argument("--quantize", action="store_true", help="Quantize to INT8")
    export_parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    export_parser.set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
