# Annotation UI Spec (minimal, fast)

## Stack
- **Frontend**: React
- **Backend**: FastAPI
- **Storage**: GCS + CSV

## Screen Layout

```
+---------------- IMAGE ----------------+
|                                      |
|   [ overlay body regions ]            |
|                                      |
+--------------------------------------+

UPPER BODY
[ covered | partial | exposed ] (per region)

LOWER BODY
[ covered | partial | exposed ] (per region)

AUTO SCORE (read-only)
upper_level: _
lower_level: _
final_level: _

[ APPROVE ]  [ CORRECT ]  [ FLAG EDGE CASE ]
```

## Reviewer Rules
- Reviewer never sets final_level directly
- Reviewer only edits region coverage
- System recomputes levels deterministically

## Productivity
- **Keyboard-only**:
  - `1` / `2` / `3` = covered / partial / exposed
  - `A` = approve
  - `F` = flag
- **Target speed**: 400–600 images/hour/person

---

## How to Run This Cleanly

**Order:**
1. Spin GPU VM
2. Run `autolabel.py` → `autolabeled.csv`
3. Human review low-confidence slice
4. Train upper and lower
5. Add fusion layer
6. Export ONNX

### Training Commands

```bash
python train.py upper train.csv val.csv models/
python train.py lower train.csv val.csv models/
```

Fusion model = small MLP/XGBoost on exported scores.

### Autolabel Notes
- Uses YOLOv8 for person detection
- MediaPipe / DensePose-like keypoints
- Simple skin + opacity heuristics
- Generates provisional `coverage_map` + `confidence`
- Anything < 0.85 confidence → human review
