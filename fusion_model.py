#!/usr/bin/env python3
"""
Fusion model for komalai: combines upper + lower model predictions.

Features:
- XGBoost fusion of [upper_logits, lower_logits, garment_attrs] → final_level
- Rule-based sanity checks (if upper >= 3 OR lower >= 3, final cannot be < 3)
- SHAP explainability showing which region triggered the decision
- ONNX export for fast inference
- Ensemble option for robustness

Usage:
    python fusion_model.py train --upper-model models/upper_best.pt --lower-model models/lower_best.pt --train-csv train.csv --val-csv val.csv --out-dir models/
    python fusion_model.py predict --model models/fusion_xgb.json --input-csv test.csv --output-csv predictions.csv
    python fusion_model.py export --model models/fusion_xgb.json --output models/fusion.onnx
"""

import argparse
import csv
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.cuda.amp import autocast
from torchvision import transforms
from tqdm import tqdm

# XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("Warning: XGBoost not available")

# SHAP for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available, explainability disabled")

# ONNX export
try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX not available")

# Import model from train.py
from train import RevealingClassifier

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

GARMENT_ATTRS = ["opacity", "fit", "cut", "coverage_continuity"]
CONTEXT_FLAGS = ["context_swimwear", "context_sportswear", "context_cultural"]

# Encoding for categorical features
OPACITY_MAP = {"opaque": 0, "semi-transparent": 1, "transparent": 2, "sheer": 3}
FIT_MAP = {"loose": 0, "normal": 1, "tight": 2, "skin-tight": 3}
CUT_MAP = {"standard": 0, "low-cut": 1, "high-cut": 2, "revealing": 3}
CONTINUITY_MAP = {"continuous": 0, "gaps": 1, "cutouts": 2, "minimal": 3}


# ─────────────────────────────────────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """Extract features from upper and lower models for fusion."""

    def __init__(
        self,
        upper_model_path: str,
        lower_model_path: str,
        device: str = "cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load upper model
        self.upper_model = self._load_model(upper_model_path)

        # Load lower model
        self.lower_model = self._load_model(lower_model_path)

        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_model(self, path: str) -> RevealingClassifier:
        """Load a trained model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)

        # Get config from checkpoint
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

    def load_image(self, path: str) -> Optional[torch.Tensor]:
        """Load and transform an image."""
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img).unsqueeze(0).to(self.device)
        except Exception as e:
            return None

    @torch.no_grad()
    def extract_features(
        self,
        upper_image_path: str,
        lower_image_path: str,
        garment_attrs: Dict[str, str],
        context_flags: Dict[str, bool]
    ) -> np.ndarray:
        """Extract fusion features from upper/lower images and metadata."""
        features = []

        # Upper model predictions (logits)
        upper_img = self.load_image(upper_image_path)
        if upper_img is not None:
            with autocast():
                upper_logits = self.upper_model(upper_img)
            upper_probs = torch.softmax(upper_logits, dim=1).cpu().numpy().flatten()
            upper_pred = upper_logits.argmax(dim=1).item() + 1  # 1-indexed
        else:
            upper_probs = np.zeros(5)
            upper_pred = 1
        features.extend(upper_probs)
        features.append(upper_pred)

        # Lower model predictions (logits)
        lower_img = self.load_image(lower_image_path)
        if lower_img is not None:
            with autocast():
                lower_logits = self.lower_model(lower_img)
            lower_probs = torch.softmax(lower_logits, dim=1).cpu().numpy().flatten()
            lower_pred = lower_logits.argmax(dim=1).item() + 1
        else:
            lower_probs = np.zeros(5)
            lower_pred = 1
        features.extend(lower_probs)
        features.append(lower_pred)

        # Garment attributes (encoded)
        features.append(OPACITY_MAP.get(garment_attrs.get("opacity", "opaque"), 0))
        features.append(FIT_MAP.get(garment_attrs.get("fit", "normal"), 1))
        features.append(CUT_MAP.get(garment_attrs.get("cut", "standard"), 0))
        features.append(CONTINUITY_MAP.get(garment_attrs.get("coverage_continuity", "continuous"), 0))

        # Context flags
        features.append(1 if context_flags.get("context_swimwear") in ["true", True, "1", 1] else 0)
        features.append(1 if context_flags.get("context_sportswear") in ["true", True, "1", 1] else 0)
        features.append(1 if context_flags.get("context_cultural") in ["true", True, "1", 1] else 0)

        # Max of upper and lower (rule-based feature)
        features.append(max(upper_pred, lower_pred))

        return np.array(features, dtype=np.float32)


def get_feature_names() -> List[str]:
    """Get names for all fusion features."""
    names = []
    # Upper probabilities and prediction
    names.extend([f"upper_prob_{i+1}" for i in range(5)])
    names.append("upper_pred")
    # Lower probabilities and prediction
    names.extend([f"lower_prob_{i+1}" for i in range(5)])
    names.append("lower_pred")
    # Garment attributes
    names.extend(["opacity", "fit", "cut", "coverage_continuity"])
    # Context flags
    names.extend(["context_swimwear", "context_sportswear", "context_cultural"])
    # Rule-based
    names.append("max_upper_lower")
    return names


# ─────────────────────────────────────────────────────────────────────────────
# Fusion Model
# ─────────────────────────────────────────────────────────────────────────────

class FusionModel:
    """XGBoost-based fusion model with sanity checks."""

    def __init__(self):
        self.model = None
        self.feature_names = get_feature_names()

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        params: Dict = None
    ) -> Dict:
        """Train the fusion model."""
        if not XGB_AVAILABLE:
            raise ImportError("XGBoost not available")

        if params is None:
            params = {
                "objective": "multi:softmax",
                "num_class": 5,
                "max_depth": 6,
                "learning_rate": 0.1,
                "n_estimators": 100,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 1,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
                "tree_method": "hist",  # Fast on GPU
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "random_state": 42
            }

        self.model = xgb.XGBClassifier(**params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=True
        )

        # Evaluate
        train_acc = (self.model.predict(X_train) == y_train).mean()
        val_acc = (self.model.predict(X_val) == y_val).mean()

        return {
            "train_accuracy": float(train_acc),
            "val_accuracy": float(val_acc)
        }

    def predict(self, X: np.ndarray, apply_rules: bool = True) -> np.ndarray:
        """Predict with optional rule-based sanity checks."""
        if self.model is None:
            raise ValueError("Model not trained")

        preds = self.model.predict(X)

        if apply_rules:
            # Rule: if upper >= 3 OR lower >= 3, final cannot be < 3
            # upper_pred is at index 5, lower_pred is at index 11
            upper_pred_idx = 5
            lower_pred_idx = 11

            for i in range(len(preds)):
                upper_pred = int(X[i, upper_pred_idx])
                lower_pred = int(X[i, lower_pred_idx])

                if upper_pred >= 3 or lower_pred >= 3:
                    preds[i] = max(preds[i], 2)  # 0-indexed, so 2 = level 3

        return preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if self.model is None:
            raise ValueError("Model not trained")
        return self.model.predict_proba(X)

    def get_shap_values(self, X: np.ndarray) -> Tuple[np.ndarray, Any]:
        """Compute SHAP values for explainability."""
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not available")

        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)
        return shap_values, explainer

    def save(self, path: str):
        """Save the fusion model."""
        if self.model is None:
            raise ValueError("Model not trained")
        self.model.save_model(path)

    def load(self, path: str):
        """Load a saved fusion model."""
        if not XGB_AVAILABLE:
            raise ImportError("XGBoost not available")
        self.model = xgb.XGBClassifier()
        self.model.load_model(path)

    def export_onnx(self, output_path: str, num_features: int = 19):
        """Export model to ONNX format."""
        if not ONNX_AVAILABLE:
            raise ImportError("ONNX not available")

        # Create dummy input
        import onnxmltools
        from onnxmltools.convert import convert_xgboost
        from onnxmltools.convert.common.data_types import FloatTensorType

        initial_type = [("input", FloatTensorType([None, num_features]))]
        onnx_model = convert_xgboost(self.model, initial_types=initial_type)
        onnx.save(onnx_model, output_path)
        print(f"ONNX model saved to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Ensemble Fusion
# ─────────────────────────────────────────────────────────────────────────────

class EnsembleFusion:
    """Ensemble of multiple fusion models for robustness."""

    def __init__(self, n_models: int = 3):
        self.n_models = n_models
        self.models = [FusionModel() for _ in range(n_models)]

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Dict:
        """Train ensemble with different random seeds."""
        results = []
        for i, model in enumerate(self.models):
            print(f"\nTraining ensemble model {i+1}/{self.n_models}")
            params = {
                "objective": "multi:softmax",
                "num_class": 5,
                "max_depth": 6,
                "learning_rate": 0.1,
                "n_estimators": 100,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": 42 + i * 100  # Different seed for each
            }
            result = model.train(X_train, y_train, X_val, y_val, params)
            results.append(result)

        return {
            "individual_results": results,
            "mean_val_accuracy": np.mean([r["val_accuracy"] for r in results])
        }

    def predict(self, X: np.ndarray, apply_rules: bool = True) -> np.ndarray:
        """Ensemble prediction (majority vote)."""
        all_preds = np.array([m.predict(X, apply_rules=False) for m in self.models])
        # Majority vote
        ensemble_preds = np.apply_along_axis(
            lambda x: np.bincount(x.astype(int), minlength=5).argmax(),
            axis=0,
            arr=all_preds
        )

        if apply_rules:
            upper_pred_idx = 5
            lower_pred_idx = 11
            for i in range(len(ensemble_preds)):
                upper_pred = int(X[i, upper_pred_idx])
                lower_pred = int(X[i, lower_pred_idx])
                if upper_pred >= 3 or lower_pred >= 3:
                    ensemble_preds[i] = max(ensemble_preds[i], 2)

        return ensemble_preds

    def save(self, out_dir: str):
        """Save all ensemble models."""
        os.makedirs(out_dir, exist_ok=True)
        for i, model in enumerate(self.models):
            model.save(os.path.join(out_dir, f"fusion_ensemble_{i}.json"))

    def load(self, out_dir: str):
        """Load ensemble models."""
        for i, model in enumerate(self.models):
            model.load(os.path.join(out_dir, f"fusion_ensemble_{i}.json"))


# ─────────────────────────────────────────────────────────────────────────────
# Data Preparation
# ─────────────────────────────────────────────────────────────────────────────

def prepare_fusion_data(
    csv_path: str,
    extractor: FeatureExtractor,
    progress: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare fusion features from CSV."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    X_list = []
    y_list = []

    iterator = tqdm(rows, desc="Extracting features") if progress else rows

    for row in iterator:
        upper_path = row.get("upper_crop_uri", row.get("image_uri", ""))
        lower_path = row.get("lower_crop_uri", row.get("image_uri", ""))

        garment_attrs = {
            "opacity": row.get("opacity", "opaque"),
            "fit": row.get("fit", "normal"),
            "cut": row.get("cut", "standard"),
            "coverage_continuity": row.get("coverage_continuity", "continuous")
        }

        context_flags = {
            "context_swimwear": row.get("context_swimwear", "false"),
            "context_sportswear": row.get("context_sportswear", "false"),
            "context_cultural": row.get("context_cultural", "false")
        }

        features = extractor.extract_features(
            upper_path, lower_path, garment_attrs, context_flags
        )
        X_list.append(features)

        # Label (0-indexed)
        label = int(row.get("revealing_level", 1)) - 1
        y_list.append(label)

    return np.array(X_list), np.array(y_list)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def cmd_train(args):
    """Train fusion model."""
    print("Loading feature extractor...")
    extractor = FeatureExtractor(args.upper_model, args.lower_model)

    print("Preparing training data...")
    X_train, y_train = prepare_fusion_data(args.train_csv, extractor)

    print("Preparing validation data...")
    X_val, y_val = prepare_fusion_data(args.val_csv, extractor)

    print(f"Train: {len(X_train)} samples")
    print(f"Val: {len(X_val)} samples")

    if args.ensemble:
        print("\nTraining ensemble model...")
        model = EnsembleFusion(n_models=3)
        results = model.train(X_train, y_train, X_val, y_val)
        model.save(args.out_dir)
        print(f"\nEnsemble saved to {args.out_dir}")
    else:
        print("\nTraining fusion model...")
        model = FusionModel()
        results = model.train(X_train, y_train, X_val, y_val)

        out_path = os.path.join(args.out_dir, "fusion_xgb.json")
        os.makedirs(args.out_dir, exist_ok=True)
        model.save(out_path)
        print(f"\nModel saved to {out_path}")

    print(f"\nResults: {results}")

    # Generate SHAP explainability report
    if SHAP_AVAILABLE and not args.ensemble:
        print("\nGenerating SHAP analysis...")
        shap_values, explainer = model.get_shap_values(X_val[:100])

        # Save feature importance
        importance = np.abs(shap_values).mean(axis=0)
        if len(importance.shape) > 1:
            importance = importance.mean(axis=0)

        feature_names = get_feature_names()
        importance_dict = {
            name: float(imp) for name, imp in zip(feature_names, importance)
        }

        with open(os.path.join(args.out_dir, "shap_importance.json"), "w") as f:
            json.dump(importance_dict, f, indent=2)
        print("SHAP importance saved")


def cmd_predict(args):
    """Run predictions with fusion model."""
    model = FusionModel()
    model.load(args.model)

    # Load feature extractor
    extractor = FeatureExtractor(args.upper_model, args.lower_model)

    # Prepare data
    X, _ = prepare_fusion_data(args.input_csv, extractor)

    # Predict
    preds = model.predict(X, apply_rules=not args.no_rules)
    probs = model.predict_proba(X)

    # Load original CSV and add predictions
    with open(args.input_csv) as f:
        rows = list(csv.DictReader(f))

    fieldnames = list(rows[0].keys()) + ["pred_level", "pred_confidence"]

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row, pred, prob in zip(rows, preds, probs):
            row["pred_level"] = int(pred) + 1  # 1-indexed
            row["pred_confidence"] = float(prob.max())
            writer.writerow(row)

    print(f"Predictions saved to {args.output_csv}")


def cmd_export(args):
    """Export fusion model to ONNX."""
    model = FusionModel()
    model.load(args.model)
    model.export_onnx(args.output)
    print(f"ONNX model exported to {args.output}")


def cmd_explain(args):
    """Generate SHAP explanations for specific predictions."""
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP not available")

    model = FusionModel()
    model.load(args.model)

    extractor = FeatureExtractor(args.upper_model, args.lower_model)
    X, y = prepare_fusion_data(args.input_csv, extractor)

    # Get predictions and SHAP values
    preds = model.predict(X)
    shap_values, explainer = model.get_shap_values(X)

    # Find most confident correct and incorrect predictions
    probs = model.predict_proba(X)
    confidences = probs.max(axis=1)
    correct = preds == y

    # Save explanation report
    report = {
        "feature_names": get_feature_names(),
        "num_samples": len(X),
        "accuracy": float(correct.mean()),
        "top_features": {}
    }

    # Get top features by importance
    importance = np.abs(shap_values).mean(axis=0)
    if len(importance.shape) > 1:
        importance = importance.mean(axis=0)

    for name, imp in sorted(
        zip(get_feature_names(), importance),
        key=lambda x: -x[1]
    )[:10]:
        report["top_features"][name] = float(imp)

    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Explanation report saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Fusion model for komalai")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train command
    train_parser = subparsers.add_parser("train", help="Train fusion model")
    train_parser.add_argument("--upper-model", required=True, help="Path to upper model checkpoint")
    train_parser.add_argument("--lower-model", required=True, help="Path to lower model checkpoint")
    train_parser.add_argument("--train-csv", required=True, help="Training CSV path")
    train_parser.add_argument("--val-csv", required=True, help="Validation CSV path")
    train_parser.add_argument("--out-dir", required=True, help="Output directory")
    train_parser.add_argument("--ensemble", action="store_true", help="Train ensemble model")
    train_parser.set_defaults(func=cmd_train)

    # Predict command
    pred_parser = subparsers.add_parser("predict", help="Run predictions")
    pred_parser.add_argument("--model", required=True, help="Fusion model path")
    pred_parser.add_argument("--upper-model", required=True, help="Upper model checkpoint")
    pred_parser.add_argument("--lower-model", required=True, help="Lower model checkpoint")
    pred_parser.add_argument("--input-csv", required=True, help="Input CSV")
    pred_parser.add_argument("--output-csv", required=True, help="Output CSV")
    pred_parser.add_argument("--no-rules", action="store_true", help="Disable rule-based checks")
    pred_parser.set_defaults(func=cmd_predict)

    # Export command
    export_parser = subparsers.add_parser("export", help="Export to ONNX")
    export_parser.add_argument("--model", required=True, help="Fusion model path")
    export_parser.add_argument("--output", required=True, help="Output ONNX path")
    export_parser.set_defaults(func=cmd_export)

    # Explain command
    explain_parser = subparsers.add_parser("explain", help="Generate SHAP explanations")
    explain_parser.add_argument("--model", required=True, help="Fusion model path")
    explain_parser.add_argument("--upper-model", required=True, help="Upper model checkpoint")
    explain_parser.add_argument("--lower-model", required=True, help="Lower model checkpoint")
    explain_parser.add_argument("--input-csv", required=True, help="Input CSV")
    explain_parser.add_argument("--output", required=True, help="Output JSON report")
    explain_parser.set_defaults(func=cmd_explain)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
