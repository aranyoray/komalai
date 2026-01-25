#!/usr/bin/env python3
"""
Evaluation script for komalai revealing classifiers.

Features:
- Confusion matrix for Level 2→3→4→5 transitions
- FP rate at Level 2→3 boundary (conservative false positives)
- FN rate at Level 4 (missed highly revealing)
- Per-region error analysis
- Stratified metrics for swimwear/sportswear/cultural contexts
- JSON output for dashboard integration
- Grad-CAM visualization for explainability

Usage:
    python eval_revealing.py --test-csv test.csv --upper-model models/upper_best.pt --lower-model models/lower_best.pt --fusion-model models/fusion_xgb.json --output-dir eval_results/
    python eval_revealing.py --test-csv test.csv --upper-model models/upper_best.pt --stratified --output-dir eval_results/
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.cuda.amp import autocast
from torchvision import transforms
from tqdm import tqdm

# For confusion matrix visualization
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

# For Grad-CAM
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False

# Import model from train.py
from train import RevealingClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Metrics Computation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalMetrics:
    """Evaluation metrics container."""
    accuracy: float
    macro_f1: float
    confusion_matrix: List[List[int]]
    per_class_accuracy: Dict[int, float]
    per_class_precision: Dict[int, float]
    per_class_recall: Dict[int, float]
    per_class_f1: Dict[int, float]

    # Boundary metrics
    fp_rate_2_to_3: float  # False positive rate at level 2→3 boundary
    fn_rate_level_4: float  # False negative rate at level 4+
    fn_rate_level_5: float  # False negative rate at level 5

    # Per-region errors
    region_error_rates: Dict[str, float]

    # Context-stratified (optional)
    context_metrics: Optional[Dict[str, Dict]] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> np.ndarray:
    """Compute confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> Dict:
    """Compute classification metrics."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)

    # Per-class metrics
    per_class_acc = {}
    per_class_prec = {}
    per_class_rec = {}
    per_class_f1 = {}

    for i in range(num_classes):
        # True positives, false positives, false negatives
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        # Accuracy for this class
        per_class_acc[i+1] = (tp + tn) / cm.sum() if cm.sum() > 0 else 0

        # Precision
        per_class_prec[i+1] = tp / (tp + fp) if (tp + fp) > 0 else 0

        # Recall
        per_class_rec[i+1] = tp / (tp + fn) if (tp + fn) > 0 else 0

        # F1
        p, r = per_class_prec[i+1], per_class_rec[i+1]
        per_class_f1[i+1] = 2 * p * r / (p + r) if (p + r) > 0 else 0

    # Overall accuracy
    accuracy = np.trace(cm) / cm.sum() if cm.sum() > 0 else 0

    # Macro F1
    macro_f1 = np.mean(list(per_class_f1.values()))

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": per_class_acc,
        "per_class_precision": per_class_prec,
        "per_class_recall": per_class_rec,
        "per_class_f1": per_class_f1
    }


def compute_boundary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute boundary-specific metrics."""
    # Level 2→3 boundary: FP rate (predicting 3+ when true is 1-2)
    # This is "conservative false positives" - flagging safe content as revealing
    mask_true_12 = y_true <= 1  # 0-indexed: levels 1-2
    fp_at_23 = (y_pred[mask_true_12] >= 2).sum() if mask_true_12.sum() > 0 else 0
    fp_rate_2_to_3 = fp_at_23 / mask_true_12.sum() if mask_true_12.sum() > 0 else 0

    # Level 4 FN rate: missing highly revealing content (predicting <4 when true is 4+)
    mask_true_4plus = y_true >= 3  # 0-indexed: levels 4+
    fn_at_4 = (y_pred[mask_true_4plus] < 3).sum() if mask_true_4plus.sum() > 0 else 0
    fn_rate_level_4 = fn_at_4 / mask_true_4plus.sum() if mask_true_4plus.sum() > 0 else 0

    # Level 5 FN rate: missing most revealing content
    mask_true_5 = y_true == 4  # 0-indexed: level 5
    fn_at_5 = (y_pred[mask_true_5] < 4).sum() if mask_true_5.sum() > 0 else 0
    fn_rate_level_5 = fn_at_5 / mask_true_5.sum() if mask_true_5.sum() > 0 else 0

    return {
        "fp_rate_2_to_3": fp_rate_2_to_3,
        "fn_rate_level_4": fn_rate_level_4,
        "fn_rate_level_5": fn_rate_level_5
    }


def compute_region_errors(
    rows: List[Dict],
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """Analyze which regions cause most errors."""
    regions = [
        "face", "neck", "chest_upper", "chest_lower",
        "abdomen_upper", "abdomen_lower", "pelvis_front", "buttocks",
        "upper_thigh", "mid_thigh", "lower_thigh",
        "back_upper", "back_mid", "back_lower"
    ]

    region_errors = defaultdict(list)

    for row, true, pred in zip(rows, y_true, y_pred):
        if true != pred:
            # This is an error - check which regions are exposed
            for region in regions:
                if row.get(region) == "exposed":
                    region_errors[region].append(1)
                elif row.get(region) == "partial":
                    region_errors[region].append(0.5)

    # Compute error rate per region
    result = {}
    for region in regions:
        if region in region_errors:
            result[region] = np.mean(region_errors[region])
        else:
            result[region] = 0.0

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Model Evaluation
# ─────────────────────────────────────────────────────────────────────────────

class ModelEvaluator:
    """Evaluates revealing classifiers."""

    def __init__(
        self,
        upper_model_path: Optional[str] = None,
        lower_model_path: Optional[str] = None,
        fusion_model_path: Optional[str] = None,
        device: str = "cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load models
        self.upper_model = None
        self.lower_model = None
        self.fusion_model = None

        if upper_model_path:
            self.upper_model = self._load_torch_model(upper_model_path)

        if lower_model_path:
            self.lower_model = self._load_torch_model(lower_model_path)

        if fusion_model_path:
            from fusion_model import FusionModel
            self.fusion_model = FusionModel()
            self.fusion_model.load(fusion_model_path)

        # Transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_torch_model(self, path: str) -> RevealingClassifier:
        """Load PyTorch model."""
        checkpoint = torch.load(path, map_location=self.device)
        config = checkpoint.get("config", {})
        model = RevealingClassifier(
            model_name=config.get("model_name", "vit_base_patch16_224"),
            num_classes=config.get("num_classes", 5),
            dropout=config.get("dropout", 0.1),
            use_attention_pooling=config.get("use_attention_pooling", True),
            budget_mode=config.get("budget_mode", False),
            pretrained=False
        )
        model.load_state_dict(checkpoint["model"])
        model.to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def predict_batch(
        self,
        model: RevealingClassifier,
        image_paths: List[str],
        batch_size: int = 32
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch prediction for a model."""
        all_preds = []
        all_probs = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    img = self.transform(img)
                    batch_images.append(img)
                except:
                    batch_images.append(torch.randn(3, 224, 224))

            batch_tensor = torch.stack(batch_images).to(self.device)

            with autocast():
                logits = model(batch_tensor)
                probs = torch.softmax(logits, dim=1)

            preds = logits.argmax(dim=1).cpu().numpy()
            probs = probs.cpu().numpy()

            all_preds.extend(preds)
            all_probs.extend(probs)

        return np.array(all_preds), np.array(all_probs)

    def evaluate(
        self,
        test_csv: str,
        stratified: bool = False
    ) -> EvalMetrics:
        """Full evaluation on test set."""
        # Load test data
        with open(test_csv) as f:
            rows = list(csv.DictReader(f))

        # Get predictions for each model
        results = {}

        if self.upper_model:
            upper_paths = [r.get("upper_crop_uri", r.get("image_uri", "")) for r in rows]
            upper_preds, upper_probs = self.predict_batch(self.upper_model, upper_paths)
            upper_true = np.array([int(r.get("upper_level", 1)) - 1 for r in rows])
            results["upper"] = compute_metrics(upper_true, upper_preds)
            results["upper"].update(compute_boundary_metrics(upper_true, upper_preds))

        if self.lower_model:
            lower_paths = [r.get("lower_crop_uri", r.get("image_uri", "")) for r in rows]
            lower_preds, lower_probs = self.predict_batch(self.lower_model, lower_paths)
            lower_true = np.array([int(r.get("lower_level", 1)) - 1 for r in rows])
            results["lower"] = compute_metrics(lower_true, lower_preds)
            results["lower"].update(compute_boundary_metrics(lower_true, lower_preds))

        # Fusion evaluation
        y_true = np.array([int(r.get("revealing_level", 1)) - 1 for r in rows])

        if self.fusion_model and self.upper_model and self.lower_model:
            from fusion_model import FeatureExtractor, prepare_fusion_data
            # Use fusion predictions
            # For now, use max(upper, lower) as simple fusion
            y_pred = np.maximum(upper_preds, lower_preds)
        elif self.upper_model and self.lower_model:
            # Simple max fusion
            y_pred = np.maximum(upper_preds, lower_preds)
        elif self.upper_model:
            y_pred = upper_preds
        elif self.lower_model:
            y_pred = lower_preds
        else:
            raise ValueError("No models loaded")

        # Compute final metrics
        metrics = compute_metrics(y_true, y_pred)
        boundary = compute_boundary_metrics(y_true, y_pred)
        region_errors = compute_region_errors(rows, y_true, y_pred)

        # Context-stratified metrics
        context_metrics = None
        if stratified:
            context_metrics = {}
            for context in ["context_swimwear", "context_sportswear", "context_cultural"]:
                mask = np.array([r.get(context) in ["true", True, "1", 1] for r in rows])
                if mask.sum() > 0:
                    context_metrics[context] = compute_metrics(y_true[mask], y_pred[mask])
                    context_metrics[context].update(compute_boundary_metrics(y_true[mask], y_pred[mask]))

        return EvalMetrics(
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            confusion_matrix=metrics["confusion_matrix"],
            per_class_accuracy=metrics["per_class_accuracy"],
            per_class_precision=metrics["per_class_precision"],
            per_class_recall=metrics["per_class_recall"],
            per_class_f1=metrics["per_class_f1"],
            fp_rate_2_to_3=boundary["fp_rate_2_to_3"],
            fn_rate_level_4=boundary["fn_rate_level_4"],
            fn_rate_level_5=boundary["fn_rate_level_5"],
            region_error_rates=region_errors,
            context_metrics=context_metrics
        )


# ─────────────────────────────────────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: List[List[int]], output_path: str):
    """Plot and save confusion matrix."""
    if not PLOTTING_AVAILABLE:
        print("Matplotlib/seaborn not available, skipping plot")
        return

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"L{i}" for i in range(1, 6)],
        yticklabels=[f"L{i}" for i in range(1, 6)]
    )
    plt.xlabel("Predicted Level")
    plt.ylabel("True Level")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_region_errors(errors: Dict[str, float], output_path: str):
    """Plot per-region error rates."""
    if not PLOTTING_AVAILABLE:
        return

    regions = list(errors.keys())
    values = list(errors.values())

    plt.figure(figsize=(12, 6))
    plt.bar(regions, values)
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Body Region")
    plt.ylabel("Error Rate")
    plt.title("Per-Region Error Analysis")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_gradcam_samples(
    model: RevealingClassifier,
    rows: List[Dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    output_dir: str,
    n_samples: int = 20
) -> None:
    """Generate Grad-CAM visualizations for top predictions."""
    if not GRADCAM_AVAILABLE:
        print("pytorch-grad-cam not available, skipping Grad-CAM")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Get target layer (last attention block for ViT)
    target_layers = [model.backbone.blocks[-1].norm1]

    cam = GradCAM(model=model, target_layers=target_layers)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Get most confident correct and incorrect
    correct_mask = y_true == y_pred
    confidences = probs.max(axis=1)

    # Top confident correct
    correct_conf = np.where(correct_mask, confidences, 0)
    top_correct_idx = np.argsort(correct_conf)[-n_samples//2:]

    # Top confident incorrect
    incorrect_conf = np.where(~correct_mask, confidences, 0)
    top_incorrect_idx = np.argsort(incorrect_conf)[-n_samples//2:]

    all_indices = list(top_correct_idx) + list(top_incorrect_idx)

    for idx in all_indices:
        row = rows[idx]
        img_path = row.get("image_uri", row.get("upper_crop_uri", ""))

        try:
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0)

            grayscale_cam = cam(input_tensor=img_tensor)
            grayscale_cam = grayscale_cam[0, :]

            # Original image for overlay
            img_np = np.array(img.resize((224, 224))) / 255.0
            visualization = show_cam_on_image(img_np.astype(np.float32), grayscale_cam, use_rgb=True)

            # Save
            status = "correct" if correct_mask[idx] else "incorrect"
            out_name = f"{status}_{idx}_true{y_true[idx]+1}_pred{y_pred[idx]+1}.jpg"
            Image.fromarray(visualization).save(os.path.join(output_dir, out_name))

        except Exception as e:
            continue

    print(f"Grad-CAM visualizations saved to {output_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate revealing classifiers")
    parser.add_argument("--test-csv", required=True, help="Test CSV path")
    parser.add_argument("--upper-model", help="Upper model checkpoint path")
    parser.add_argument("--lower-model", help="Lower model checkpoint path")
    parser.add_argument("--fusion-model", help="Fusion model path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--stratified", action="store_true", help="Compute stratified metrics by context")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM visualizations")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize evaluator
    evaluator = ModelEvaluator(
        upper_model_path=args.upper_model,
        lower_model_path=args.lower_model,
        fusion_model_path=args.fusion_model
    )

    print("Running evaluation...")
    metrics = evaluator.evaluate(args.test_csv, stratified=args.stratified)

    # Save JSON results
    json_path = os.path.join(args.output_dir, "eval_results.json")
    with open(json_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    print(f"Results saved to {json_path}")

    # Print summary
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Macro F1: {metrics.macro_f1:.4f}")
    print(f"\nBoundary Metrics:")
    print(f"  FP rate (Level 2→3): {metrics.fp_rate_2_to_3:.4f}")
    print(f"  FN rate (Level 4+):  {metrics.fn_rate_level_4:.4f}")
    print(f"  FN rate (Level 5):   {metrics.fn_rate_level_5:.4f}")

    print(f"\nPer-class F1:")
    for level, f1 in metrics.per_class_f1.items():
        print(f"  Level {level}: {f1:.4f}")

    # Plot confusion matrix
    if PLOTTING_AVAILABLE:
        cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
        plot_confusion_matrix(metrics.confusion_matrix, cm_path)
        print(f"\nConfusion matrix saved to {cm_path}")

        # Plot region errors
        region_path = os.path.join(args.output_dir, "region_errors.png")
        plot_region_errors(metrics.region_error_rates, region_path)
        print(f"Region error plot saved to {region_path}")

    # Stratified results
    if metrics.context_metrics:
        print("\nContext-Stratified Metrics:")
        for context, ctx_metrics in metrics.context_metrics.items():
            print(f"\n  {context}:")
            print(f"    Accuracy: {ctx_metrics['accuracy']:.4f}")
            print(f"    FP rate (2→3): {ctx_metrics['fp_rate_2_to_3']:.4f}")

    # Grad-CAM
    if args.gradcam and evaluator.upper_model:
        print("\nGenerating Grad-CAM visualizations...")
        with open(args.test_csv) as f:
            rows = list(csv.DictReader(f))
        upper_paths = [r.get("upper_crop_uri", r.get("image_uri", "")) for r in rows]
        preds, probs = evaluator.predict_batch(evaluator.upper_model, upper_paths)
        y_true = np.array([int(r.get("upper_level", 1)) - 1 for r in rows])
        generate_gradcam_samples(
            evaluator.upper_model,
            rows, y_true, preds, probs,
            os.path.join(args.output_dir, "gradcam")
        )

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
