import cv2
import numpy as np
from ultralytics import YOLO

PERSON_MODEL = YOLO("yolov8x.pt")

REGIONS = {
    "upper": ["chest_upper", "chest_lower", "abdomen_upper", "abdomen_lower", "back_upper", "back_mid", "back_lower"],
    "lower": ["pelvis_front", "buttocks", "upper_thigh", "mid_thigh", "lower_thigh"]
}

def skin_ratio(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 30, 60])
    upper = np.array([20, 150, 255])
    mask = cv2.inRange(hsv, lower, upper)
    return np.sum(mask > 0) / mask.size

def classify_region(crop):
    r = skin_ratio(crop)
    if r < 0.05:
        return "covered", 0.95
    if r < 0.25:
        return "partial", 0.8
    return "exposed", 0.9

def autolabel(image_path):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    det = PERSON_MODEL(img)[0]
    if len(det.boxes) != 1:
        return None  # reject: multi or zero person

    x1, y1, x2, y2 = map(int, det.boxes.xyxy[0])
    person = img[y1:y2, x1:x2]

    H = y2 - y1
    upper_crop = person[:int(0.55 * H)]
    lower_crop = person[int(0.45 * H):]

    coverage = {}
    confs = []

    for region in REGIONS["upper"]:
        label, c = classify_region(upper_crop)
        coverage[region] = label
        confs.append(c)

    for region in REGIONS["lower"]:
        label, c = classify_region(lower_crop)
        coverage[region] = label
        confs.append(c)

    confidence = float(np.mean(confs))
    return coverage, confidence
