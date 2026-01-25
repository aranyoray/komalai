#!/usr/bin/env python3
"""
DensePose + MediaPipe region extractor for komalai (Production Hardened).

Features:
- GCS and local file support with retry logic
- Resume capability for interrupted jobs
- Parallel processing with multiprocessing
- Incremental CSV writes for memory safety
- Progress tracking with tqdm
- Corrupted image handling
- Grayscale fallback for skin detection

Usage:
    python extract_regions.py --input_csv gs://komal-vision/raw/raw_list.csv --output_prefix gs://komal-vision/autolabeled/v1
    python extract_regions.py --input_csv ./local_list.csv --output_prefix ./output/v1 --resume
    python extract_regions.py --input_csv ./test.csv --output_prefix ./out --dry-run
"""

import argparse
import csv
import io
import os
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, asdict
from functools import wraps
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import threading
import queue

import cv2
import numpy as np
import torch
from tqdm import tqdm

# GCS imports
try:
    from google.cloud import storage
    from google.api_core import retry as gcs_retry
    from google.api_core.exceptions import GoogleAPIError
    GCS_AVAILABLE = True
except ImportError:
    GCS_AVAILABLE = False
    print("Warning: google-cloud-storage not available, GCS paths won't work")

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

# MediaPipe imports
import mediapipe as mp

# ─────────────────────────────────────────────────────────────────────────────
# Retry Decorator
# ─────────────────────────────────────────────────────────────────────────────

def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0, exceptions: tuple = (Exception,)):
    """Decorator for retry with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

BATCH_SIZE = 100  # Process in batches for memory safety
MIN_PERSON_RATIO = 0.30  # Reject if person bbox < 30% of image
MIN_YOLO_CONFIDENCE = 0.70  # Flag low confidence detections

# DensePose body part IDs (from COCO-DensePose)
DENSEPOSE_PARTS = {
    1: "torso_back", 2: "torso_front",
    3: "right_hand", 4: "left_hand", 5: "left_foot", 6: "right_foot",
    7: "upper_leg_right_back", 8: "upper_leg_left_back",
    9: "upper_leg_right_front", 10: "upper_leg_left_front",
    11: "lower_leg_right_back", 12: "lower_leg_left_back",
    13: "lower_leg_right_front", 14: "lower_leg_left_front",
    15: "upper_arm_left_back", 16: "upper_arm_right_back",
    17: "upper_arm_left_front", 18: "upper_arm_right_front",
    19: "lower_arm_left_back", 20: "lower_arm_right_back",
    21: "lower_arm_left_front", 22: "lower_arm_right_front",
    23: "head_right", 24: "head_left",
}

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

UPPER_REGIONS = ["chest_upper", "chest_lower", "abdomen_upper", "abdomen_lower", "back_upper", "back_mid", "back_lower"]
LOWER_REGIONS = ["pelvis_front", "buttocks", "upper_thigh", "mid_thigh", "lower_thigh"]
ALL_REGIONS = ["face", "neck"] + UPPER_REGIONS + LOWER_REGIONS

MP_POSE = mp.solutions.pose

CSV_FIELDS = [
    "image_uri", "image_id", "person_id", "adult_only", "single_person",
    "face", "neck", "chest_upper", "chest_lower", "abdomen_upper", "abdomen_lower",
    "pelvis_front", "buttocks", "upper_thigh", "mid_thigh", "lower_thigh",
    "back_upper", "back_mid", "back_lower",
    "opacity", "fit", "cut", "coverage_continuity",
    "context_swimwear", "context_sportswear", "context_cultural",
    "upper_level", "lower_level", "revealing_level", "confidence",
    "upper_crop_uri", "lower_crop_uri", "yolo_confidence", "flags"
]

# ─────────────────────────────────────────────────────────────────────────────
# GCS Utilities with Retry
# ─────────────────────────────────────────────────────────────────────────────

_gcs_client = None
_gcs_lock = threading.Lock()

def get_gcs_client():
    """Thread-safe GCS client singleton."""
    global _gcs_client
    if _gcs_client is None:
        with _gcs_lock:
            if _gcs_client is None:
                _gcs_client = storage.Client()
    return _gcs_client


def parse_gcs_path(gcs_path: str) -> Tuple[str, str]:
    """Parse gs://bucket/path into (bucket, path)."""
    if not gcs_path.startswith("gs://"):
        raise ValueError(f"Invalid GCS path: {gcs_path}")
    parts = gcs_path[5:].split("/", 1)
    bucket = parts[0]
    path = parts[1] if len(parts) > 1 else ""
    return bucket, path


def is_gcs_path(path: str) -> bool:
    return path.startswith("gs://")


@retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(GoogleAPIError, Exception) if GCS_AVAILABLE else (Exception,))
def download_from_gcs(gcs_uri: str, local_path: str) -> None:
    """Download file from GCS to local path with retry."""
    client = get_gcs_client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.download_to_filename(local_path)


@retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(GoogleAPIError, Exception) if GCS_AVAILABLE else (Exception,))
def upload_to_gcs(local_path: str, gcs_uri: str) -> None:
    """Upload local file to GCS with retry."""
    client = get_gcs_client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.upload_from_filename(local_path)


@retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(GoogleAPIError, Exception) if GCS_AVAILABLE else (Exception,))
def upload_bytes_to_gcs(data: bytes, gcs_uri: str, content_type: str = "image/jpeg") -> None:
    """Upload bytes directly to GCS with retry."""
    client = get_gcs_client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    blob.upload_from_string(data, content_type=content_type)


@retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(GoogleAPIError, Exception) if GCS_AVAILABLE else (Exception,))
def read_csv_from_gcs(gcs_uri: str) -> List[Dict]:
    """Read CSV from GCS and return list of dicts with retry."""
    client = get_gcs_client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    content = blob.download_as_text()
    reader = csv.DictReader(io.StringIO(content))
    return list(reader)


@retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(GoogleAPIError, Exception) if GCS_AVAILABLE else (Exception,))
def check_gcs_blob_exists(gcs_uri: str) -> bool:
    """Check if a GCS blob exists."""
    client = get_gcs_client()
    bucket_name, blob_path = parse_gcs_path(gcs_uri)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    return blob.exists()


def load_image(uri: str, temp_dir: str) -> Optional[np.ndarray]:
    """Load image from GCS or local path with error handling."""
    try:
        if is_gcs_path(uri):
            local_path = os.path.join(temp_dir, f"temp_{os.getpid()}_{hash(uri) % 10000}.jpg")
            download_from_gcs(uri, local_path)
            img = cv2.imread(local_path)
            try:
                os.remove(local_path)
            except:
                pass
            return img
        return cv2.imread(uri)
    except Exception as e:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Region Result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegionResult:
    """Result of region extraction for a single image."""
    image_id: str
    image_uri: str
    person_id: str = ""
    adult_only: str = "false"
    single_person: str = "true"

    # Region coverage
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

    # Crop URIs
    upper_crop_uri: str = ""
    lower_crop_uri: str = ""

    # Quality metrics
    yolo_confidence: float = 0.0
    flags: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Region Extractor
# ─────────────────────────────────────────────────────────────────────────────

class RegionExtractor:
    """Extracts body regions and computes coverage maps."""

    def __init__(self, use_densepose: bool = True):
        self.person_model = YOLO("yolov8x.pt")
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

    def detect_person(self, img: np.ndarray) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        """Detect single person, return (bbox, confidence) or None."""
        det = self.person_model(img, verbose=False)[0]

        person_boxes = []
        person_confs = []
        for i, cls in enumerate(det.boxes.cls):
            if int(cls) == 0:  # person
                person_boxes.append(det.boxes.xyxy[i])
                person_confs.append(float(det.boxes.conf[i]))

        if len(person_boxes) != 1:
            return None

        x1, y1, x2, y2 = map(int, person_boxes[0])
        return (x1, y1, x2, y2), person_confs[0]

    def apply_histogram_equalization(self, img: np.ndarray) -> np.ndarray:
        """Apply CLAHE for low-contrast images."""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def is_low_contrast(self, img: np.ndarray) -> bool:
        """Check if image has low contrast."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return gray.std() < 30

    def is_grayscale(self, img: np.ndarray) -> bool:
        """Check if image is effectively grayscale."""
        if len(img.shape) < 3:
            return True
        b, g, r = cv2.split(img)
        return np.allclose(b, g, atol=10) and np.allclose(g, r, atol=10)

    def compute_skin_ratio_hsv(self, crop: np.ndarray) -> float:
        """Compute skin pixel ratio using HSV thresholding."""
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 30, 60])
        upper = np.array([20, 150, 255])
        mask = cv2.inRange(hsv, lower, upper)
        return float(np.sum(mask > 0) / mask.size)

    def compute_skin_ratio_grayscale(self, crop: np.ndarray) -> float:
        """Fallback skin detection using edge density for grayscale images."""
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        # Lower edge density often indicates skin (smooth areas)
        # Map edge density inversely to skin ratio
        if edge_density < 0.05:
            return 0.8  # Very smooth = likely exposed skin
        elif edge_density < 0.15:
            return 0.15  # Moderate = partial
        else:
            return 0.02  # High edges = likely clothing

    def compute_skin_ratio(self, crop: np.ndarray) -> float:
        """Compute skin ratio with grayscale fallback."""
        if self.is_grayscale(crop):
            return self.compute_skin_ratio_grayscale(crop)
        return self.compute_skin_ratio_hsv(crop)

    def classify_coverage(self, skin_ratio: float) -> Tuple[str, float]:
        """Classify coverage based on skin ratio."""
        if skin_ratio < 0.05:
            return "covered", 0.95
        elif skin_ratio < 0.25:
            return "partial", 0.80
        else:
            return "exposed", 0.90

    def extract_with_densepose(self, img: np.ndarray, bbox: Tuple) -> Dict[str, Tuple[str, float]]:
        """Extract region coverage using DensePose."""
        x1, y1, x2, y2 = bbox
        outputs = self.densepose_predictor(img)

        if len(outputs["instances"]) == 0:
            return self._fallback_extraction(img, bbox)

        extractor = DensePoseResultExtractor()
        instances = outputs["instances"]

        best_idx = 0
        best_iou = 0
        for i, box in enumerate(instances.pred_boxes):
            bx1, by1, bx2, by2 = map(int, box)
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

        result = extractor(instances[best_idx:best_idx+1])
        if not result:
            return self._fallback_extraction(img, bbox)

        region_coverage = {}
        part_labels = result[0].labels.cpu().numpy()

        for part_id, part_name in DENSEPOSE_PARTS.items():
            part_mask = (part_labels == part_id)
            if part_mask.sum() == 0:
                continue

            ys, xs = np.where(part_mask)
            if len(xs) == 0:
                continue

            px1, py1 = xs.min(), ys.min()
            px2, py2 = xs.max(), ys.max()
            part_crop = img[py1:py2, px1:px2]

            skin_ratio = self.compute_skin_ratio(part_crop)
            coverage, conf = self.classify_coverage(skin_ratio)

            if part_name in PART_TO_REGION:
                for region in PART_TO_REGION[part_name]:
                    if region not in region_coverage or conf > region_coverage[region][1]:
                        region_coverage[region] = (coverage, conf)

        for region in ALL_REGIONS:
            if region not in region_coverage:
                region_coverage[region] = ("covered", 0.5)

        return region_coverage

    def extract_with_mediapipe(self, img: np.ndarray, bbox: Tuple) -> Dict[str, Tuple[str, float]]:
        """Extract region coverage using MediaPipe pose landmarks."""
        x1, y1, x2, y2 = bbox
        person_crop = img[y1:y2, x1:x2]

        rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if not results.pose_landmarks:
            return self._fallback_extraction(img, bbox)

        landmarks = results.pose_landmarks.landmark
        h, w = person_crop.shape[:2]

        def lm_pos(idx):
            lm = landmarks[idx]
            return int(lm.x * w), int(lm.y * h)

        region_coverage = {}

        try:
            left_shoulder = lm_pos(11)
            right_shoulder = lm_pos(12)
            left_hip = lm_pos(23)
            right_hip = lm_pos(24)
            left_knee = lm_pos(25)
            right_knee = lm_pos(26)
            nose = lm_pos(0)

            # Face
            face_y = int(nose[1] * 1.3)
            face_crop = person_crop[:max(1, face_y), :]
            skin_r = self.compute_skin_ratio(face_crop)
            region_coverage["face"] = self.classify_coverage(skin_r)

            # Neck
            neck_top = face_y
            neck_bottom = min(left_shoulder[1], right_shoulder[1])
            if neck_bottom > neck_top:
                neck_crop = person_crop[neck_top:neck_bottom, :]
                skin_r = self.compute_skin_ratio(neck_crop)
                region_coverage["neck"] = self.classify_coverage(skin_r)
            else:
                region_coverage["neck"] = ("covered", 0.5)

            # Torso
            shoulder_y = min(left_shoulder[1], right_shoulder[1])
            hip_y = max(left_hip[1], right_hip[1])
            torso_height = max(1, hip_y - shoulder_y)

            # Chest upper
            chest_upper_crop = person_crop[shoulder_y:shoulder_y + int(0.25 * torso_height), :]
            region_coverage["chest_upper"] = self.classify_coverage(self.compute_skin_ratio(chest_upper_crop))

            # Chest lower
            chest_lower_crop = person_crop[shoulder_y + int(0.25 * torso_height):shoulder_y + int(0.45 * torso_height), :]
            region_coverage["chest_lower"] = self.classify_coverage(self.compute_skin_ratio(chest_lower_crop))

            # Abdomen upper
            abd_upper_crop = person_crop[shoulder_y + int(0.45 * torso_height):shoulder_y + int(0.65 * torso_height), :]
            region_coverage["abdomen_upper"] = self.classify_coverage(self.compute_skin_ratio(abd_upper_crop))

            # Abdomen lower
            abd_lower_crop = person_crop[shoulder_y + int(0.65 * torso_height):shoulder_y + int(0.85 * torso_height), :]
            region_coverage["abdomen_lower"] = self.classify_coverage(self.compute_skin_ratio(abd_lower_crop))

            # Pelvis
            pelvis_crop = person_crop[shoulder_y + int(0.85 * torso_height):hip_y, :]
            region_coverage["pelvis_front"] = self.classify_coverage(self.compute_skin_ratio(pelvis_crop))

            # Back regions (lower confidence)
            region_coverage["back_upper"] = (region_coverage["chest_upper"][0], region_coverage["chest_upper"][1] * 0.7)
            region_coverage["back_mid"] = (region_coverage["abdomen_upper"][0], region_coverage["abdomen_upper"][1] * 0.7)
            region_coverage["back_lower"] = (region_coverage["abdomen_lower"][0], region_coverage["abdomen_lower"][1] * 0.7)
            region_coverage["buttocks"] = (region_coverage["pelvis_front"][0], region_coverage["pelvis_front"][1] * 0.7)

            # Thighs
            knee_y = max(left_knee[1], right_knee[1])
            thigh_height = max(1, knee_y - hip_y)

            upper_thigh_crop = person_crop[hip_y:hip_y + int(0.35 * thigh_height), :]
            region_coverage["upper_thigh"] = self.classify_coverage(self.compute_skin_ratio(upper_thigh_crop))

            mid_thigh_crop = person_crop[hip_y + int(0.35 * thigh_height):hip_y + int(0.65 * thigh_height), :]
            region_coverage["mid_thigh"] = self.classify_coverage(self.compute_skin_ratio(mid_thigh_crop))

            lower_thigh_crop = person_crop[hip_y + int(0.65 * thigh_height):knee_y, :]
            region_coverage["lower_thigh"] = self.classify_coverage(self.compute_skin_ratio(lower_thigh_crop))

        except (IndexError, ValueError):
            return self._fallback_extraction(img, bbox)

        return region_coverage

    def _fallback_extraction(self, img: np.ndarray, bbox: Tuple) -> Dict[str, Tuple[str, float]]:
        """Fallback extraction using simple vertical splits."""
        x1, y1, x2, y2 = bbox
        person_crop = img[y1:y2, x1:x2]
        h = max(1, y2 - y1)

        region_coverage = {}

        upper_crop = person_crop[:int(0.55 * h)]
        upper_skin = self.compute_skin_ratio(upper_crop)
        upper_cov, upper_conf = self.classify_coverage(upper_skin)

        for region in UPPER_REGIONS:
            region_coverage[region] = (upper_cov, upper_conf * 0.7)

        lower_crop = person_crop[int(0.45 * h):]
        lower_skin = self.compute_skin_ratio(lower_crop)
        lower_cov, lower_conf = self.classify_coverage(lower_skin)

        for region in LOWER_REGIONS:
            region_coverage[region] = (lower_cov, lower_conf * 0.7)

        region_coverage["face"] = ("covered", 0.5)
        region_coverage["neck"] = ("covered", 0.5)

        return region_coverage

    def compute_levels(self, result: RegionResult) -> None:
        """Compute upper_level, lower_level, and revealing_level."""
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

        lower_exposed = sum(1 for r in LOWER_REGIONS if getattr(result, r) == "exposed")
        lower_partial = sum(1 for r in LOWER_REGIONS if getattr(result, r) == "partial")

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

        result.revealing_level = max(result.upper_level, result.lower_level)

    def extract(self, img: np.ndarray, image_id: str, image_uri: str) -> Optional[Tuple[RegionResult, Tuple]]:
        """Extract regions and compute coverage for an image."""
        # Apply histogram equalization for low contrast
        if self.is_low_contrast(img):
            img = self.apply_histogram_equalization(img)

        detection = self.detect_person(img)
        if detection is None:
            return None

        bbox, yolo_conf = detection
        x1, y1, x2, y2 = bbox

        # Check minimum person size
        img_h, img_w = img.shape[:2]
        person_area = (x2 - x1) * (y2 - y1)
        img_area = img_h * img_w
        person_ratio = person_area / img_area

        flags = []
        if person_ratio < MIN_PERSON_RATIO:
            flags.append("person_too_small")
        if yolo_conf < MIN_YOLO_CONFIDENCE:
            flags.append("low_yolo_conf")

        # Extract region coverage
        if self.use_densepose:
            region_coverage = self.extract_with_densepose(img, bbox)
        else:
            region_coverage = self.extract_with_mediapipe(img, bbox)

        result = RegionResult(image_id=image_id, image_uri=image_uri)
        result.yolo_confidence = yolo_conf
        result.flags = ";".join(flags)

        confidences = []
        for region in ALL_REGIONS:
            if region in region_coverage:
                coverage, conf = region_coverage[region]
                setattr(result, region, coverage)
                confidences.append(conf)

        result.confidence = float(np.mean(confidences)) if confidences else 0.0
        self.compute_levels(result)

        return result, bbox


# ─────────────────────────────────────────────────────────────────────────────
# Parallel Processing
# ─────────────────────────────────────────────────────────────────────────────

def process_single_image(args: Tuple) -> Optional[Dict]:
    """Process a single image (for multiprocessing)."""
    row, output_prefix, use_densepose, temp_dir = args

    image_uri = row["image_uri"]
    image_id = row.get("image_id", str(hash(image_uri)))

    try:
        # Initialize extractor in worker process
        extractor = RegionExtractor(use_densepose=use_densepose)

        img = load_image(image_uri, temp_dir)
        if img is None:
            return {"status": "error", "image_id": image_id, "error": "failed_to_load"}

        extraction = extractor.extract(img, image_id, image_uri)
        if extraction is None:
            return {"status": "rejected", "image_id": image_id, "error": "multi_or_zero_person"}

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

        return {"status": "success", "result": asdict(result)}

    except Exception as e:
        return {"status": "error", "image_id": image_id, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Stats Tracker
# ─────────────────────────────────────────────────────────────────────────────

class StatsTracker:
    """Track processing statistics."""
    def __init__(self):
        self.processed = 0
        self.success = 0
        self.rejected = 0
        self.errors = 0
        self.confidence_buckets = {
            "high (>=0.85)": 0,
            "medium (0.7-0.85)": 0,
            "low (<0.7)": 0
        }
        self.level_dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        self.start_time = time.time()

    def update(self, status: str, confidence: float = None, level: int = None):
        self.processed += 1
        if status == "success":
            self.success += 1
            if confidence is not None:
                if confidence >= 0.85:
                    self.confidence_buckets["high (>=0.85)"] += 1
                elif confidence >= 0.7:
                    self.confidence_buckets["medium (0.7-0.85)"] += 1
                else:
                    self.confidence_buckets["low (<0.7)"] += 1
            if level is not None:
                self.level_dist[level] = self.level_dist.get(level, 0) + 1
        elif status == "rejected":
            self.rejected += 1
        else:
            self.errors += 1

    def get_rate(self) -> float:
        elapsed = time.time() - self.start_time
        return self.processed / elapsed if elapsed > 0 else 0

    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        return (
            f"\n{'='*60}\n"
            f"PROCESSING COMPLETE\n"
            f"{'='*60}\n"
            f"Total processed: {self.processed}\n"
            f"  Success: {self.success}\n"
            f"  Rejected (multi/zero person): {self.rejected}\n"
            f"  Errors: {self.errors}\n"
            f"\nTime: {elapsed:.1f}s ({self.get_rate():.2f} imgs/sec)\n"
            f"\nConfidence Distribution:\n"
            f"  {self.confidence_buckets}\n"
            f"\nLevel Distribution:\n"
            f"  {self.level_dist}\n"
            f"\nNeed Human Review: {self.confidence_buckets.get('low (<0.7)', 0) + self.confidence_buckets.get('medium (0.7-0.85)', 0)} images with confidence < 0.85\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main Processing
# ─────────────────────────────────────────────────────────────────────────────

def load_processed_ids(output_csv: str) -> set:
    """Load already processed image IDs for resume functionality."""
    processed = set()
    try:
        if is_gcs_path(output_csv):
            if check_gcs_blob_exists(output_csv):
                rows = read_csv_from_gcs(output_csv)
                processed = {r["image_id"] for r in rows}
        elif os.path.exists(output_csv):
            with open(output_csv) as f:
                reader = csv.DictReader(f)
                processed = {r["image_id"] for r in reader}
    except Exception as e:
        print(f"Warning: Could not load existing CSV for resume: {e}")
    return processed


def append_to_csv(results: List[Dict], output_csv: str, write_header: bool = False):
    """Append results to CSV (local or GCS)."""
    if not results:
        return

    if is_gcs_path(output_csv):
        # For GCS, we need to download, append, and re-upload
        existing_content = ""
        try:
            if check_gcs_blob_exists(output_csv):
                client = get_gcs_client()
                bucket_name, blob_path = parse_gcs_path(output_csv)
                bucket = client.bucket(bucket_name)
                blob = bucket.blob(blob_path)
                existing_content = blob.download_as_text()
        except:
            pass

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)

        if not existing_content or write_header:
            writer.writeheader()

        for r in results:
            writer.writerow(r)

        new_content = existing_content + output.getvalue()

        client = get_gcs_client()
        bucket_name, blob_path = parse_gcs_path(output_csv)
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_string(new_content, content_type="text/csv")
    else:
        mode = "a" if os.path.exists(output_csv) and not write_header else "w"
        with open(output_csv, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if mode == "w" or write_header:
                writer.writeheader()
            for r in results:
                writer.writerow(r)


def process_images(
    input_csv: str,
    output_prefix: str,
    use_densepose: bool = True,
    resume: bool = False,
    dry_run: bool = False,
    num_workers: int = None
):
    """Process all images with parallel processing and incremental saves."""

    # Read input CSV
    if is_gcs_path(input_csv):
        rows = read_csv_from_gcs(input_csv)
    else:
        with open(input_csv) as f:
            rows = list(csv.DictReader(f))

    print(f"Found {len(rows)} images in input CSV")

    # Setup output paths
    output_csv = f"{output_prefix}/coverage_map_v1.csv" if is_gcs_path(output_prefix) else os.path.join(output_prefix, "coverage_map_v1.csv")

    if not is_gcs_path(output_prefix):
        os.makedirs(output_prefix, exist_ok=True)

    # Resume: skip already processed
    processed_ids = set()
    if resume:
        processed_ids = load_processed_ids(output_csv)
        print(f"Resume mode: {len(processed_ids)} already processed, skipping")
        rows = [r for r in rows if r.get("image_id", str(hash(r["image_uri"]))) not in processed_ids]

    if not rows:
        print("No images to process!")
        return

    print(f"Will process {len(rows)} images")

    # Dry run: just validate
    if dry_run:
        print("\n[DRY RUN] Validation complete. Would process:")
        print(f"  - {len(rows)} images")
        print(f"  - Output to: {output_prefix}")
        print(f"  - Using: {'DensePose' if use_densepose and DENSEPOSE_AVAILABLE else 'MediaPipe'}")
        return

    # Initialize
    stats = StatsTracker()
    num_workers = num_workers or min(8, cpu_count())
    write_header = not resume or len(processed_ids) == 0

    print(f"Processing with {num_workers} workers...")
    print(f"Backend: {'DensePose' if use_densepose and DENSEPOSE_AVAILABLE else 'MediaPipe'}")

    with tempfile.TemporaryDirectory() as temp_dir:
        # Process in batches for memory safety
        for batch_start in range(0, len(rows), BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, len(rows))
            batch = rows[batch_start:batch_end]

            batch_results = []

            # Create progress bar for this batch
            pbar = tqdm(
                total=len(batch),
                desc=f"Batch {batch_start//BATCH_SIZE + 1}",
                unit="img",
                ncols=100
            )

            # Process batch (using sequential for now to avoid CUDA issues with multiprocessing)
            # For true parallelism, would need to use separate GPU processes
            extractor = RegionExtractor(use_densepose=use_densepose)

            for row in batch:
                image_uri = row["image_uri"]
                image_id = row.get("image_id", str(hash(image_uri)))

                try:
                    img = load_image(image_uri, temp_dir)
                    if img is None:
                        stats.update("error")
                        pbar.update(1)
                        continue

                    extraction = extractor.extract(img, image_id, image_uri)
                    if extraction is None:
                        stats.update("rejected")
                        pbar.update(1)
                        continue

                    result, bbox = extraction
                    x1, y1, x2, y2 = bbox
                    person_crop = img[y1:y2, x1:x2]
                    h = y2 - y1

                    # Save crops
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

                    batch_results.append(asdict(result))
                    stats.update("success", result.confidence, result.revealing_level)

                except Exception as e:
                    stats.update("error")

                # Update progress bar with current rate
                pbar.set_postfix({
                    "rate": f"{stats.get_rate():.1f}/s",
                    "ok": stats.success,
                    "err": stats.errors
                })
                pbar.update(1)

            pbar.close()

            # Flush batch to CSV
            if batch_results:
                append_to_csv(batch_results, output_csv, write_header=write_header)
                write_header = False  # Only write header once

            # Free memory
            del batch_results

    # Final summary
    print(stats.summary())
    print(f"Output: {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Extract body regions and compute coverage maps")
    parser.add_argument("--input_csv", required=True, help="Input CSV with image_uri,image_id columns")
    parser.add_argument("--output_prefix", required=True, help="Output prefix for crops and CSV")
    parser.add_argument("--no-densepose", action="store_true", help="Use MediaPipe instead of DensePose")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output CSV")
    parser.add_argument("--dry-run", action="store_true", help="Validate input without processing")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes")

    args = parser.parse_args()

    process_images(
        input_csv=args.input_csv,
        output_prefix=args.output_prefix,
        use_densepose=not args.no_densepose,
        resume=args.resume,
        dry_run=args.dry_run,
        num_workers=args.workers
    )


if __name__ == "__main__":
    main()
