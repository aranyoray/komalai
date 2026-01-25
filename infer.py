#!/usr/bin/env python3
"""
Inference script for komalai revealing classifiers.

Features:
- Single image and batch inference
- PyTorch and ONNX backend support
- LRU caching for repeated images
- GPU warmup for consistent latency
- Batch processing up to 32 images on L4

Usage:
    python infer.py single --image path/to/image.jpg --model models/upper_best.pt
    python infer.py batch --input-csv images.csv --output-csv predictions.csv --model models/upper_best.pt
    python infer.py single --image path/to/image.jpg --onnx-model models/upper.onnx
"""

import argparse
import csv
import hashlib
import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from PIL import Image
from torch.cuda.amp import autocast
from torchvision import transforms
from tqdm import tqdm

# ONNX Runtime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

# Import model from train.py
from train import RevealingClassifier, set_seed

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

CACHE_SIZE = 1000
WARMUP_ITERATIONS = 10
MAX_BATCH_SIZE = 32

# ─────────────────────────────────────────────────────────────────────────────
# Caching
# ─────────────────────────────────────────────────────────────────────────────

def get_image_hash(image_path: str) -> str:
    """Get hash of image file for caching."""
    try:
        with open(image_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except:
        return hashlib.md5(image_path.encode()).hexdigest()


class PredictionCache:
    """LRU cache for predictions."""

    def __init__(self, max_size: int = CACHE_SIZE):
        self.max_size = max_size
        self.cache = {}
        self.access_order = []

    def get(self, key: str) -> Optional[Dict]:
        """Get cached prediction."""
        if key in self.cache:
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        return None

    def put(self, key: str, value: Dict):
        """Cache a prediction."""
        if key in self.cache:
            self.access_order.remove(key)
        elif len(self.cache) >= self.max_size:
            oldest = self.access_order.pop(0)
            del self.cache[oldest]

        self.cache[key] = value
        self.access_order.append(key)


# ─────────────────────────────────────────────────────────────────────────────
# Inference Engine
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class InferenceResult:
    """Single inference result."""
    image_path: str
    predicted_level: int  # 1-indexed
    confidence: float
    probabilities: List[float]
    latency_ms: float
    cached: bool = False


class InferenceEngine:
    """Inference engine with caching and batch support."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        onnx_path: Optional[str] = None,
        device: str = "cuda",
        enable_cache: bool = True,
        warmup: bool = True
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_onnx = onnx_path is not None
        self.cache = PredictionCache() if enable_cache else None

        # Image transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        if self.use_onnx:
            self._init_onnx(onnx_path)
        else:
            self._init_pytorch(model_path)

        if warmup:
            self._warmup()

    def _init_pytorch(self, model_path: str):
        """Initialize PyTorch model."""
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint.get("config", {})

        self.model = RevealingClassifier(
            model_name=config.get("model_name", "vit_base_patch16_224"),
            num_classes=config.get("num_classes", 5),
            dropout=0.0,  # No dropout at inference
            use_attention_pooling=config.get("use_attention_pooling", True),
            budget_mode=config.get("budget_mode", False),
            pretrained=False
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()

    def _init_onnx(self, onnx_path: str):
        """Initialize ONNX runtime session."""
        if not ONNX_AVAILABLE:
            raise ImportError("ONNX Runtime not available")

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.ort_session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.ort_session.get_inputs()[0].name
        self.model = None

    def _warmup(self):
        """Run warmup iterations to initialize CUDA."""
        print(f"Running {WARMUP_ITERATIONS} warmup iterations...")
        dummy = torch.randn(1, 3, 224, 224)

        for _ in range(WARMUP_ITERATIONS):
            if self.use_onnx:
                self.ort_session.run(None, {self.input_name: dummy.numpy()})
            else:
                dummy_gpu = dummy.to(self.device)
                with torch.no_grad(), autocast():
                    _ = self.model(dummy_gpu)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print("Warmup complete")

    def load_image(self, path: str) -> Optional[torch.Tensor]:
        """Load and transform an image."""
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img)
        except Exception as e:
            print(f"Failed to load {path}: {e}")
            return None

    @torch.no_grad()
    def predict_single(self, image_path: str) -> InferenceResult:
        """Predict for a single image."""
        # Check cache
        if self.cache:
            cache_key = get_image_hash(image_path)
            cached = self.cache.get(cache_key)
            if cached:
                return InferenceResult(
                    image_path=image_path,
                    predicted_level=cached["level"],
                    confidence=cached["confidence"],
                    probabilities=cached["probabilities"],
                    latency_ms=0.0,
                    cached=True
                )

        start_time = time.perf_counter()

        # Load image
        img_tensor = self.load_image(image_path)
        if img_tensor is None:
            return InferenceResult(
                image_path=image_path,
                predicted_level=1,
                confidence=0.0,
                probabilities=[1.0, 0.0, 0.0, 0.0, 0.0],
                latency_ms=0.0
            )

        # Run inference
        if self.use_onnx:
            input_array = img_tensor.unsqueeze(0).numpy()
            outputs = self.ort_session.run(None, {self.input_name: input_array})
            logits = torch.tensor(outputs[0])
        else:
            img_tensor = img_tensor.unsqueeze(0).to(self.device)
            with autocast():
                logits = self.model(img_tensor)

        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        pred_level = int(probs.argmax()) + 1  # 1-indexed
        confidence = float(probs.max())

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Cache result
        if self.cache:
            self.cache.put(cache_key, {
                "level": pred_level,
                "confidence": confidence,
                "probabilities": probs.tolist()
            })

        return InferenceResult(
            image_path=image_path,
            predicted_level=pred_level,
            confidence=confidence,
            probabilities=probs.tolist(),
            latency_ms=latency_ms
        )

    @torch.no_grad()
    def predict_batch(
        self,
        image_paths: List[str],
        batch_size: int = MAX_BATCH_SIZE
    ) -> List[InferenceResult]:
        """Batch prediction for multiple images."""
        results = []
        uncached_indices = []
        uncached_paths = []

        # Check cache first
        for i, path in enumerate(image_paths):
            if self.cache:
                cache_key = get_image_hash(path)
                cached = self.cache.get(cache_key)
                if cached:
                    results.append(InferenceResult(
                        image_path=path,
                        predicted_level=cached["level"],
                        confidence=cached["confidence"],
                        probabilities=cached["probabilities"],
                        latency_ms=0.0,
                        cached=True
                    ))
                    continue

            uncached_indices.append(i)
            uncached_paths.append(path)
            results.append(None)  # Placeholder

        if not uncached_paths:
            return results

        # Process uncached images in batches
        for batch_start in range(0, len(uncached_paths), batch_size):
            batch_end = min(batch_start + batch_size, len(uncached_paths))
            batch_paths = uncached_paths[batch_start:batch_end]
            batch_indices = uncached_indices[batch_start:batch_end]

            start_time = time.perf_counter()

            # Load batch
            batch_tensors = []
            valid_indices = []
            for i, path in enumerate(batch_paths):
                tensor = self.load_image(path)
                if tensor is not None:
                    batch_tensors.append(tensor)
                    valid_indices.append(i)

            if not batch_tensors:
                continue

            # Stack and predict
            batch_input = torch.stack(batch_tensors)

            if self.use_onnx:
                outputs = self.ort_session.run(None, {self.input_name: batch_input.numpy()})
                logits = torch.tensor(outputs[0])
            else:
                batch_input = batch_input.to(self.device)
                with autocast():
                    logits = self.model(batch_input)

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            latency_ms = (time.perf_counter() - start_time) * 1000 / len(valid_indices)

            # Store results
            for i, valid_idx in enumerate(valid_indices):
                actual_idx = batch_indices[valid_idx]
                path = batch_paths[valid_idx]
                pred_probs = probs[i]
                pred_level = int(pred_probs.argmax()) + 1
                confidence = float(pred_probs.max())

                result = InferenceResult(
                    image_path=path,
                    predicted_level=pred_level,
                    confidence=confidence,
                    probabilities=pred_probs.tolist(),
                    latency_ms=latency_ms
                )
                results[actual_idx] = result

                # Cache
                if self.cache:
                    cache_key = get_image_hash(path)
                    self.cache.put(cache_key, {
                        "level": pred_level,
                        "confidence": confidence,
                        "probabilities": pred_probs.tolist()
                    })

        # Fill in failed predictions
        for i, result in enumerate(results):
            if result is None:
                results[i] = InferenceResult(
                    image_path=image_paths[i],
                    predicted_level=1,
                    confidence=0.0,
                    probabilities=[1.0, 0.0, 0.0, 0.0, 0.0],
                    latency_ms=0.0
                )

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Fusion Inference
# ─────────────────────────────────────────────────────────────────────────────

class FusionInferenceEngine:
    """Inference with upper + lower + fusion models."""

    def __init__(
        self,
        upper_model_path: str,
        lower_model_path: str,
        fusion_model_path: Optional[str] = None,
        device: str = "cuda"
    ):
        self.upper_engine = InferenceEngine(model_path=upper_model_path, device=device)
        self.lower_engine = InferenceEngine(model_path=lower_model_path, device=device)

        self.fusion_model = None
        if fusion_model_path:
            from fusion_model import FusionModel
            self.fusion_model = FusionModel()
            self.fusion_model.load(fusion_model_path)

    def predict(
        self,
        upper_image_path: str,
        lower_image_path: str,
        garment_attrs: Optional[Dict] = None,
        context_flags: Optional[Dict] = None
    ) -> Dict:
        """Run full fusion prediction."""
        upper_result = self.upper_engine.predict_single(upper_image_path)
        lower_result = self.lower_engine.predict_single(lower_image_path)

        if self.fusion_model:
            from fusion_model import FeatureExtractor, get_feature_names
            # Build feature vector
            features = []
            features.extend(upper_result.probabilities)
            features.append(upper_result.predicted_level)
            features.extend(lower_result.probabilities)
            features.append(lower_result.predicted_level)

            # Garment attrs
            garment_attrs = garment_attrs or {}
            from fusion_model import OPACITY_MAP, FIT_MAP, CUT_MAP, CONTINUITY_MAP
            features.append(OPACITY_MAP.get(garment_attrs.get("opacity", "opaque"), 0))
            features.append(FIT_MAP.get(garment_attrs.get("fit", "normal"), 1))
            features.append(CUT_MAP.get(garment_attrs.get("cut", "standard"), 0))
            features.append(CONTINUITY_MAP.get(garment_attrs.get("coverage_continuity", "continuous"), 0))

            # Context flags
            context_flags = context_flags or {}
            features.append(1 if context_flags.get("context_swimwear") else 0)
            features.append(1 if context_flags.get("context_sportswear") else 0)
            features.append(1 if context_flags.get("context_cultural") else 0)

            # Max rule
            features.append(max(upper_result.predicted_level, lower_result.predicted_level))

            X = np.array([features], dtype=np.float32)
            pred = self.fusion_model.predict(X, apply_rules=True)[0]
            final_level = int(pred) + 1
        else:
            # Simple max fusion
            final_level = max(upper_result.predicted_level, lower_result.predicted_level)

        return {
            "upper_level": upper_result.predicted_level,
            "lower_level": lower_result.predicted_level,
            "final_level": final_level,
            "upper_confidence": upper_result.confidence,
            "lower_confidence": lower_result.confidence,
            "latency_ms": upper_result.latency_ms + lower_result.latency_ms
        }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def cmd_single(args):
    """Single image inference."""
    if args.onnx_model:
        engine = InferenceEngine(onnx_path=args.onnx_model, enable_cache=not args.no_cache)
    else:
        engine = InferenceEngine(model_path=args.model, enable_cache=not args.no_cache)

    result = engine.predict_single(args.image)

    print(f"\nImage: {result.image_path}")
    print(f"Predicted Level: {result.predicted_level}")
    print(f"Confidence: {result.confidence:.4f}")
    print(f"Probabilities: {[f'{p:.4f}' for p in result.probabilities]}")
    print(f"Latency: {result.latency_ms:.2f}ms")
    print(f"Cached: {result.cached}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "image": result.image_path,
                "level": result.predicted_level,
                "confidence": result.confidence,
                "probabilities": result.probabilities,
                "latency_ms": result.latency_ms
            }, f, indent=2)


def cmd_batch(args):
    """Batch inference."""
    # Load input CSV
    with open(args.input_csv) as f:
        rows = list(csv.DictReader(f))

    image_paths = [r.get("image_uri", r.get("upper_crop_uri", "")) for r in rows]

    if args.onnx_model:
        engine = InferenceEngine(onnx_path=args.onnx_model, enable_cache=not args.no_cache)
    else:
        engine = InferenceEngine(model_path=args.model, enable_cache=not args.no_cache)

    print(f"Processing {len(image_paths)} images...")
    start_time = time.time()

    results = engine.predict_batch(image_paths, batch_size=args.batch_size)

    total_time = time.time() - start_time
    cached_count = sum(1 for r in results if r.cached)

    print(f"\nProcessed {len(results)} images in {total_time:.2f}s")
    print(f"Throughput: {len(results) / total_time:.1f} images/sec")
    print(f"Cached: {cached_count}/{len(results)}")

    # Write output CSV
    fieldnames = list(rows[0].keys()) + ["pred_level", "pred_confidence"]

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row, result in zip(rows, results):
            row["pred_level"] = result.predicted_level
            row["pred_confidence"] = f"{result.confidence:.4f}"
            writer.writerow(row)

    print(f"Results saved to {args.output_csv}")


def cmd_fusion(args):
    """Fusion inference."""
    engine = FusionInferenceEngine(
        upper_model_path=args.upper_model,
        lower_model_path=args.lower_model,
        fusion_model_path=args.fusion_model
    )

    result = engine.predict(args.upper_image, args.lower_image)

    print(f"\nUpper Level: {result['upper_level']}")
    print(f"Lower Level: {result['lower_level']}")
    print(f"Final Level: {result['final_level']}")
    print(f"Latency: {result['latency_ms']:.2f}ms")


def main():
    parser = argparse.ArgumentParser(description="Inference for revealing classifiers")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Single
    single_parser = subparsers.add_parser("single", help="Single image inference")
    single_parser.add_argument("--image", required=True, help="Image path")
    single_parser.add_argument("--model", help="PyTorch model path")
    single_parser.add_argument("--onnx-model", help="ONNX model path")
    single_parser.add_argument("--output", help="Output JSON path")
    single_parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    single_parser.set_defaults(func=cmd_single)

    # Batch
    batch_parser = subparsers.add_parser("batch", help="Batch inference")
    batch_parser.add_argument("--input-csv", required=True, help="Input CSV")
    batch_parser.add_argument("--output-csv", required=True, help="Output CSV")
    batch_parser.add_argument("--model", help="PyTorch model path")
    batch_parser.add_argument("--onnx-model", help="ONNX model path")
    batch_parser.add_argument("--batch-size", type=int, default=MAX_BATCH_SIZE, help="Batch size")
    batch_parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    batch_parser.set_defaults(func=cmd_batch)

    # Fusion
    fusion_parser = subparsers.add_parser("fusion", help="Fusion inference")
    fusion_parser.add_argument("--upper-image", required=True, help="Upper crop image")
    fusion_parser.add_argument("--lower-image", required=True, help="Lower crop image")
    fusion_parser.add_argument("--upper-model", required=True, help="Upper model path")
    fusion_parser.add_argument("--lower-model", required=True, help="Lower model path")
    fusion_parser.add_argument("--fusion-model", help="Fusion model path")
    fusion_parser.set_defaults(func=cmd_fusion)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
