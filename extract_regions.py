#!/usr/bin/env python3
"""
DensePose + MediaPipe region extractor for komalai.

Extracts body regions, computes coverage maps, and generates training CSVs.

Usage:
    python extract_regions.py --input_csv gs://komal-vision/raw/raw_list.csv --output_prefix gs://komal-vision/autolabeled/v1
    python extract_regions.py --input_csv ./local_list.csv --output_prefix ./output/v1
"""

import argparse
import csv
import io
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from google.cloud import storage
from ultralytics import YOLO

# DensePose imports
try:
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from densepose import add_densepose_config
    from densepose.vis.extractor import DensePoseResultExtractor
    DENSEPOSE_AVAILABLE = True
except ImportError:
    DENSEPOSE_AVAILABLE = False
    print("Warning: DensePose not available, falling back to MediaPipe + heuristics")

# MediaPipe imports
import mediapipe as mp

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

PERSON_MODEL = None  # Lazy load

# DensePose body part IDs (from COCO-DensePose)
DENSEPOSE_PARTS = {
    1: "torso_back",
    2: "torso_front",
    3: "right_hand",
    4: "left_hand",
    5: "left_foot",
    6: "right_foot",
    7: "upper_leg_right_back",
    8: "upper_leg_left_back",
    9: "upper_leg_right_front",
    10: "upper_leg_left_front",
    11: "lower_leg_right_back",
    12: "lower_leg_left_back",
    13: "lower_leg_right_front",
    14: "lower_leg_left_front",
    15: "upper_arm_left_back",
    16: "upper_arm_right_back",
    17: "upper_arm_left_front",
    18: "upper_arm_right_front",
    19: "lower_arm_left_back",
    20: "lower_arm_right_back",
    21: "lower_arm_left_front",
    22: "lower_arm_right_front",
    23: "head_right",
    24: "head_left",
}

# Mapping DensePose parts to our schema regions
PART_TO_REGION = {
    "torso_front": ["chest_upper", "chest_lower", "abdomen_upper", "abdomen_lower", "pelvis_front"],
    "torso_back": ["back_upper", "back_mid", "back_lower", "buttocks"],
    "upper_leg_right_front": ["upper_thigh", "mid_thigh"],
    "upper_leg_left_front": ["upper_thigh", "mid_thigh"],
    "upper_leg_right_back": ["upper_thigh", "mid_thigh", "buttocks"],
    "upper_leg_left_back": ["upper_thigh", "mid_thigh", "buttocks"],
    "lower_leg_right_front": ["lower_thigh"],
    "lower_leg_left_front": ["lower_thigh"],
    "lower_leg_right_back": ["lower_thigh"],
    "lower_leg_left_back": ["lower_thigh"],
    "head_right": ["face"],
    "head_left": ["face"],
}

# Schema regions
UPPER_REGIONS = ["chest_upper", "chest_lower", "abdomen_upper", "abdomen_lower", "back_upper", "back_mid", "back_lower"]
LOWER_REGIONS = ["pelvis_front", "buttocks", "upper_thigh", "mid_thigh", "lower_thigh"]
ALL_REGIONS = ["face", "neck"] + UPPER_REGIONS + LOWER_REGIONS

# MediaPipe pose landmarks for region estimation
MP_POSE = mp.solutions.pose

# ─────────────────────────────────────────────────────────────────────────────
# GCS Utilities
# ─────────────────────────────────────────────────────────────────────────────

def parse_gcs_path(gcs_path: str) -> tuple[str, str]:
    """Parse gs://bucket/path into (bucket, path)."""
    if not gcs_path.startswith("gs://"):
        raise ValueError(f"Invalid GCS path: {gcs_path}")
    parts = gcs_path[5:].split("/", 1)
    bucket = parts[0]
    path = parts[1] if len(parts) > 1 else ""
    return bucket, path


def is_gcs_path(path: str) -> bool:
    return path.startswith("gs://")


def download_from_gcs(gcs_uri: str, local_path: str) -> None:
    """Download file from GCS to local path."""
    client = storage.Client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.download_to_filename(local_path)


def upload_to_gcs(local_path: str, gcs_uri: str) -> None:
    """Upload local file to GCS."""
    client = storage.Client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.upload_from_filename(local_path)


def upload_bytes_to_gcs(data: bytes, gcs_uri: str, content_type: str = "image/jpeg") -> None:
    """Upload bytes directly to GCS."""
    client = storage.Client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.upload_from_string(data, content_type=content_type)


def read_csv_from_gcs(gcs_uri: str) -> list[dict]:
    """Read CSV from GCS and return list of dicts."""
    client = storage.Client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    content = blob.download_as_text()
    reader = csv.DictReader(io.StringIO(content))
    return list(reader)


def load_image(uri: str, temp_dir: str) -> np.ndarray:
    """Load image from GCS or local path."""
    if is_gcs_path(uri):
        local_path = os.path.join(temp_dir, os.path.basename(uri))
        download_from_gcs(uri, local_path)
        img = cv2.imread(local_path)
        os.remove(local_path)
        return img
    return cv2.imread(uri)


# ─────────────────────────────────────────────────────────────────────────────
# Region Extraction
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegionResult:
    """Result of region extraction for a single image."""
    image_id: str
    image_uri: str
    person_id: str = ""
    adult_only: str = "false"
    single_person: str = "true"

    # Region coverage: covered / partial / exposed
    face: str = "covered"
    neck: str = "covered"
    chest_upper: str = "covered"
    chest_lower: str = "covered"
    abdomen_upper: str = "covered"
    abdomen_lower: str = "covered"
    pelvis_front: str = "covered"
    buttocks: str = "covered"
    upper_thigh: str = "covered"
    mid_thigh: str = "covered"
    lower_thigh: str = "covered"
    back_upper: str = "covered"
    back_mid: str = "covered"
    back_lower: str = "covered"

    # Garment attributes
    opacity: str = "opaque"
    fit: str = "normal"
    cut: str = "standard"
    coverage_continuity: str = "continuous"

    # Context flags
    context_swimwear: str = "false"
    context_sportswear: str = "false"
    context_cultural: str = "false"

    # Computed levels
    upper_level: int = 1
    lower_level: int = 1
    revealing_level: int = 1
    confidence: float = 0.0

    # Crop URIs (populated after saving)
    upper_crop_uri: str = ""
    lower_crop_uri: str = ""


class RegionExtractor:
    """Extracts body regions and computes coverage maps."""

    def __init__(self, use_densepose: bool = True):
        global PERSON_MODEL
        if PERSON_MODEL is None:
            PERSON_MODEL = YOLO("yolov8x.pt")
        self.person_model = PERSON_MODEL

        self.use_densepose = use_densepose and DENSEPOSE_AVAILABLE
        self.densepose_predictor = None
        self.pose = None

        if self.use_densepose:
            self._init_densepose()
        else:
            self._init_mediapipe()

    def _init_densepose(self):
        """Initialize DensePose predictor."""
        cfg = get_cfg()
        add_densepose_config(cfg)
        cfg.merge_from_file("detectron2/projects/DensePose/configs/densepose_rcnn_R_101_FPN_DL_s1x.yaml")
        cfg.MODEL.WEIGHTS = "https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_101_FPN_DL_s1x/165712097/model_final_844d15.pkl"
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.densepose_predictor = DefaultPredictor(cfg)

    def _init_mediapipe(self):
        """Initialize MediaPipe pose."""
        self.pose = MP_POSE.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=True,
            min_detection_confidence=0.5
        )

    def detect_person(self, img: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        """Detect single person, return bbox or None."""
        det = self.person_model(img, verbose=False)[0]

        # Filter for person class (0 in COCO)
        person_boxes = []
        for i, cls in enumerate(det.boxes.cls):
            if int(cls) == 0:  # person
                person_boxes.append(det.boxes.xyxy[i])

        if len(person_boxes) != 1:
            return None  # Reject multi or zero person

        x1, y1, x2, y2 = map(int, person_boxes[0])
        return x1, y1, x2, y2

    def compute_skin_ratio(self, crop: np.ndarray) -> float:
        """Compute skin pixel ratio using HSV thresholding."""
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Skin tone range in HSV
        lower = np.array([0, 30, 60])
        upper = np.array([20, 150, 255])
        mask = cv2.inRange(hsv, lower, upper)
        return float(np.sum(mask > 0) / mask.size)

    def classify_coverage(self, skin_ratio: float) -> tuple[str, float]:
        """Classify coverage based on skin ratio."""
        if skin_ratio < 0.05:
            return "covered", 0.95
        elif skin_ratio < 0.25:
            return "partial", 0.80
        else:
            return "exposed", 0.90

    def extract_with_densepose(self, img: np.ndarray, bbox: tuple) -> dict[str, tuple[str, float]]:
        """Extract region coverage using DensePose."""
        x1, y1, x2, y2 = bbox

        # Run DensePose
        outputs = self.densepose_predictor(img)

        if len(outputs["instances"]) == 0:
            return self._fallback_extraction(img, bbox)

        # Get DensePose results
        extractor = DensePoseResultExtractor()
        instances = outputs["instances"]

        # Find instance overlapping with our bbox
        best_idx = 0
        best_iou = 0
        for i, box in enumerate(instances.pred_boxes):
            bx1, by1, bx2, by2 = map(int, box)
            # Compute IoU
            ix1, iy1 = max(x1, bx1), max(y1, by1)
            ix2, iy2 = min(x2, bx2), min(y2, by2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                union = (x2 - x1) * (y2 - y1) + (bx2 - bx1) * (by2 - by1) - inter
                iou = inter / union if union > 0 else 0
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

        if best_iou < 0.3:
            return self._fallback_extraction(img, bbox)

        # Extract body part segmentation
        result = extractor(instances[best_idx:best_idx+1])
        if not result:
            return self._fallback_extraction(img, bbox)

        # Analyze each body part
        region_coverage = {}
        part_labels = result[0].labels.cpu().numpy()

        for part_id, part_name in DENSEPOSE_PARTS.items():
            part_mask = (part_labels == part_id)
            if part_mask.sum() == 0:
                continue

            # Get crop for this part
            ys, xs = np.where(part_mask)
            if len(xs) == 0:
                continue

            px1, py1 = xs.min(), ys.min()
            px2, py2 = xs.max(), ys.max()
            part_crop = img[py1:py2, px1:px2]

            skin_ratio = self.compute_skin_ratio(part_crop)
            coverage, conf = self.classify_coverage(skin_ratio)

            # Map to our regions
            if part_name in PART_TO_REGION:
                for region in PART_TO_REGION[part_name]:
                    if region not in region_coverage or conf > region_coverage[region][1]:
                        region_coverage[region] = (coverage, conf)

        # Fill missing regions with defaults
        for region in ALL_REGIONS:
            if region not in region_coverage:
                region_coverage[region] = ("covered", 0.5)

        return region_coverage

    def extract_with_mediapipe(self, img: np.ndarray, bbox: tuple) -> dict[str, tuple[str, float]]:
        """Extract region coverage using MediaPipe pose landmarks."""
        x1, y1, x2, y2 = bbox
        person_crop = img[y1:y2, x1:x2]

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if not results.pose_landmarks:
            return self._fallback_extraction(img, bbox)

        landmarks = results.pose_landmarks.landmark
        h, w = person_crop.shape[:2]

        # Get key landmark positions
        def lm_pos(idx):
            lm = landmarks[idx]
            return int(lm.x * w), int(lm.y * h)

        region_coverage = {}

        # Shoulder and hip positions for torso segmentation
        try:
            left_shoulder = lm_pos(11)
            right_shoulder = lm_pos(12)
            left_hip = lm_pos(23)
            right_hip = lm_pos(24)
            left_knee = lm_pos(25)
            right_knee = lm_pos(26)
            nose = lm_pos(0)

            # Face region
            face_y = int(nose[1] * 1.3)
            face_crop = person_crop[:face_y, :]
            skin_r = self.compute_skin_ratio(face_crop)
            region_coverage["face"] = self.classify_coverage(skin_r)

            # Neck region
            neck_top = face_y
            neck_bottom = min(left_shoulder[1], right_shoulder[1])
            neck_crop = person_crop[neck_top:neck_bottom, :]
            skin_r = self.compute_skin_ratio(neck_crop)
            region_coverage["neck"] = self.classify_coverage(skin_r)

            # Upper torso (shoulders to mid-chest)
            shoulder_y = min(left_shoulder[1], right_shoulder[1])
            hip_y = max(left_hip[1], right_hip[1])
            torso_height = hip_y - shoulder_y

            # Chest upper (top 25% of torso)
            chest_upper_crop = person_crop[shoulder_y:shoulder_y + int(0.25 * torso_height), :]
            skin_r = self.compute_skin_ratio(chest_upper_crop)
            region_coverage["chest_upper"] = self.classify_coverage(skin_r)

            # Chest lower (25-45% of torso)
            chest_lower_crop = person_crop[shoulder_y + int(0.25 * torso_height):shoulder_y + int(0.45 * torso_height), :]
            skin_r = self.compute_skin_ratio(chest_lower_crop)
            region_coverage["chest_lower"] = self.classify_coverage(skin_r)

            # Abdomen upper (45-65% of torso)
            abd_upper_crop = person_crop[shoulder_y + int(0.45 * torso_height):shoulder_y + int(0.65 * torso_height), :]
            skin_r = self.compute_skin_ratio(abd_upper_crop)
            region_coverage["abdomen_upper"] = self.classify_coverage(skin_r)

            # Abdomen lower (65-85% of torso)
            abd_lower_crop = person_crop[shoulder_y + int(0.65 * torso_height):shoulder_y + int(0.85 * torso_height), :]
            skin_r = self.compute_skin_ratio(abd_lower_crop)
            region_coverage["abdomen_lower"] = self.classify_coverage(skin_r)

            # Pelvis front (85-100% of torso)
            pelvis_crop = person_crop[shoulder_y + int(0.85 * torso_height):hip_y, :]
            skin_r = self.compute_skin_ratio(pelvis_crop)
            region_coverage["pelvis_front"] = self.classify_coverage(skin_r)

            # Back regions (use same as front with lower confidence - can't see back)
            region_coverage["back_upper"] = (region_coverage["chest_upper"][0], region_coverage["chest_upper"][1] * 0.7)
            region_coverage["back_mid"] = (region_coverage["abdomen_upper"][0], region_coverage["abdomen_upper"][1] * 0.7)
            region_coverage["back_lower"] = (region_coverage["abdomen_lower"][0], region_coverage["abdomen_lower"][1] * 0.7)
            region_coverage["buttocks"] = (region_coverage["pelvis_front"][0], region_coverage["pelvis_front"][1] * 0.7)

            # Thigh regions
            knee_y = max(left_knee[1], right_knee[1])
            thigh_height = knee_y - hip_y

            # Upper thigh (0-35%)
            upper_thigh_crop = person_crop[hip_y:hip_y + int(0.35 * thigh_height), :]
            skin_r = self.compute_skin_ratio(upper_thigh_crop)
            region_coverage["upper_thigh"] = self.classify_coverage(skin_r)

            # Mid thigh (35-65%)
            mid_thigh_crop = person_crop[hip_y + int(0.35 * thigh_height):hip_y + int(0.65 * thigh_height), :]
            skin_r = self.compute_skin_ratio(mid_thigh_crop)
            region_coverage["mid_thigh"] = self.classify_coverage(skin_r)

            # Lower thigh (65-100%)
            lower_thigh_crop = person_crop[hip_y + int(0.65 * thigh_height):knee_y, :]
            skin_r = self.compute_skin_ratio(lower_thigh_crop)
            region_coverage["lower_thigh"] = self.classify_coverage(skin_r)

        except (IndexError, ValueError):
            return self._fallback_extraction(img, bbox)

        return region_coverage

    def _fallback_extraction(self, img: np.ndarray, bbox: tuple) -> dict[str, tuple[str, float]]:
        """Fallback extraction using simple vertical splits."""
        x1, y1, x2, y2 = bbox
        person_crop = img[y1:y2, x1:x2]
        h = y2 - y1

        region_coverage = {}

        # Upper body (top 55%)
        upper_crop = person_crop[:int(0.55 * h)]
        upper_skin = self.compute_skin_ratio(upper_crop)
        upper_cov, upper_conf = self.classify_coverage(upper_skin)

        for region in UPPER_REGIONS:
            region_coverage[region] = (upper_cov, upper_conf * 0.7)  # Lower confidence for fallback

        # Lower body (bottom 55%, overlapping)
        lower_crop = person_crop[int(0.45 * h):]
        lower_skin = self.compute_skin_ratio(lower_crop)
        lower_cov, lower_conf = self.classify_coverage(lower_skin)

        for region in LOWER_REGIONS:
            region_coverage[region] = (lower_cov, lower_conf * 0.7)

        # Face and neck defaults
        region_coverage["face"] = ("covered", 0.5)
        region_coverage["neck"] = ("covered", 0.5)

        return region_coverage

    def compute_levels(self, result: RegionResult) -> None:
        """Compute upper_level, lower_level, and revealing_level from region coverage."""
        # Upper level scoring
        upper_exposed = sum(1 for r in UPPER_REGIONS if getattr(result, r) == "exposed")
        upper_partial = sum(1 for r in UPPER_REGIONS if getattr(result, r) == "partial")

        if upper_exposed >= 4:
            result.upper_level = 5
        elif upper_exposed >= 2:
            result.upper_level = 4
        elif upper_exposed >= 1 or upper_partial >= 3:
            result.upper_level = 3
        elif upper_partial >= 1:
            result.upper_level = 2
        else:
            result.upper_level = 1

        # Lower level scoring
        lower_exposed = sum(1 for r in LOWER_REGIONS if getattr(result, r) == "exposed")
        lower_partial = sum(1 for r in LOWER_REGIONS if getattr(result, r) == "partial")

        # Sensitive regions
        pelvis_exposed = result.pelvis_front == "exposed"
        buttocks_exposed = result.buttocks == "exposed"

        if pelvis_exposed or buttocks_exposed:
            result.lower_level = 5
        elif lower_exposed >= 3:
            result.lower_level = 4
        elif lower_exposed >= 1 or lower_partial >= 2:
            result.lower_level = 3
        elif lower_partial >= 1:
            result.lower_level = 2
        else:
            result.lower_level = 1

        # Final revealing level = max of upper and lower
        result.revealing_level = max(result.upper_level, result.lower_level)

    def extract(self, img: np.ndarray, image_id: str, image_uri: str) -> Optional[RegionResult]:
        """Extract regions and compute coverage for an image."""
        bbox = self.detect_person(img)
        if bbox is None:
            return None

        # Extract region coverage
        if self.use_densepose:
            region_coverage = self.extract_with_densepose(img, bbox)
        else:
            region_coverage = self.extract_with_mediapipe(img, bbox)

        # Create result
        result = RegionResult(image_id=image_id, image_uri=image_uri)

        # Set region coverage
        confidences = []
        for region in ALL_REGIONS:
            if region in region_coverage:
                coverage, conf = region_coverage[region]
                setattr(result, region, coverage)
                confidences.append(conf)

        result.confidence = float(np.mean(confidences)) if confidences else 0.0

        # Compute levels
        self.compute_levels(result)

        return result, bbox


# ─────────────────────────────────────────────────────────────────────────────
# Main Processing
# ─────────────────────────────────────────────────────────────────────────────

def process_images(input_csv: str, output_prefix: str, use_densepose: bool = True):
    """Process all images from input CSV and generate outputs."""

    # Read input CSV
    if is_gcs_path(input_csv):
        rows = read_csv_from_gcs(input_csv)
    else:
        with open(input_csv) as f:
            rows = list(csv.DictReader(f))

    print(f"Processing {len(rows)} images...")

    # Initialize extractor
    extractor = RegionExtractor(use_densepose=use_densepose)

    results = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for i, row in enumerate(rows):
            image_uri = row["image_uri"]
            image_id = row.get("image_id", str(i))

            print(f"[{i+1}/{len(rows)}] Processing {image_id}...")

            try:
                img = load_image(image_uri, temp_dir)
                if img is None:
                    print(f"  Failed to load image")
                    continue

                extraction = extractor.extract(img, image_id, image_uri)
                if extraction is None:
                    print(f"  Rejected: multi/zero person")
                    continue

                result, bbox = extraction
                x1, y1, x2, y2 = bbox
                person_crop = img[y1:y2, x1:x2]
                h = y2 - y1

                # Save upper crop
                upper_crop = person_crop[:int(0.55 * h)]
                upper_filename = f"{image_id}_upper.jpg"
                if is_gcs_path(output_prefix):
                    upper_uri = f"{output_prefix}/upper_crops/{upper_filename}"
                    _, upper_bytes = cv2.imencode(".jpg", upper_crop)
                    upload_bytes_to_gcs(upper_bytes.tobytes(), upper_uri)
                else:
                    upper_dir = os.path.join(output_prefix, "upper_crops")
                    os.makedirs(upper_dir, exist_ok=True)
                    upper_uri = os.path.join(upper_dir, upper_filename)
                    cv2.imwrite(upper_uri, upper_crop)
                result.upper_crop_uri = upper_uri

                # Save lower crop
                lower_crop = person_crop[int(0.45 * h):]
                lower_filename = f"{image_id}_lower.jpg"
                if is_gcs_path(output_prefix):
                    lower_uri = f"{output_prefix}/lower_crops/{lower_filename}"
                    _, lower_bytes = cv2.imencode(".jpg", lower_crop)
                    upload_bytes_to_gcs(lower_bytes.tobytes(), lower_uri)
                else:
                    lower_dir = os.path.join(output_prefix, "lower_crops")
                    os.makedirs(lower_dir, exist_ok=True)
                    lower_uri = os.path.join(lower_dir, lower_filename)
                    cv2.imwrite(lower_uri, lower_crop)
                result.lower_crop_uri = lower_uri

                results.append(result)

                print(f"  upper_level={result.upper_level} lower_level={result.lower_level} conf={result.confidence:.2f}")

            except Exception as e:
                print(f"  Error: {e}")
                continue

    # Write output CSV
    csv_fields = [
        "image_uri", "image_id", "person_id", "adult_only", "single_person",
        "face", "neck", "chest_upper", "chest_lower", "abdomen_upper", "abdomen_lower",
        "pelvis_front", "buttocks", "upper_thigh", "mid_thigh", "lower_thigh",
        "back_upper", "back_mid", "back_lower",
        "opacity", "fit", "cut", "coverage_continuity",
        "context_swimwear", "context_sportswear", "context_cultural",
        "upper_level", "lower_level", "revealing_level", "confidence",
        "upper_crop_uri", "lower_crop_uri"
    ]

    output_csv = f"{output_prefix}/coverage_map_v1.csv" if is_gcs_path(output_prefix) else os.path.join(output_prefix, "coverage_map_v1.csv")

    if is_gcs_path(output_csv):
        # Write to temp file then upload
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for result in results:
                writer.writerow({field: getattr(result, field) for field in csv_fields})
            temp_csv = f.name
        upload_to_gcs(temp_csv, output_csv)
        os.remove(temp_csv)
    else:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        with open(output_csv, "w") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for result in results:
                writer.writerow({field: getattr(result, field) for field in csv_fields})

    print(f"\nDone! Processed {len(results)}/{len(rows)} images")
    print(f"Output: {output_csv}")

    # Summary stats
    low_conf = sum(1 for r in results if r.confidence < 0.85)
    print(f"Low confidence (<0.85): {low_conf} images → need human review")

    level_dist = {}
    for r in results:
        level_dist[r.revealing_level] = level_dist.get(r.revealing_level, 0) + 1
    print(f"Level distribution: {level_dist}")


def main():
    parser = argparse.ArgumentParser(description="Extract body regions and compute coverage maps")
    parser.add_argument("--input_csv", required=True, help="Input CSV with image_uri,image_id columns (GCS or local)")
    parser.add_argument("--output_prefix", required=True, help="Output prefix for crops and CSV (GCS or local)")
    parser.add_argument("--no-densepose", action="store_true", help="Use MediaPipe instead of DensePose")

    args = parser.parse_args()

    process_images(
        input_csv=args.input_csv,
        output_prefix=args.output_prefix,
        use_densepose=not args.no_densepose
    )


if __name__ == "__main__":
    main()
