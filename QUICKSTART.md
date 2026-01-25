# Komalai Quickstart Guide

Production-ready body region classification pipeline for content moderation.

## VM Setup (g2-standard-8 with L4 GPU, asia-south1)

### 1. Create VM
```bash
gcloud compute instances create komalai-vm \
  --zone=asia-south1-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --maintenance-policy=TERMINATE
```

### 2. SSH and Install
```bash
# SSH into VM
gcloud compute ssh komalai-vm --zone=asia-south1-a

# Update system
sudo apt update && sudo apt install -y git python3-pip

# Clone repo
git clone https://github.com/YOUR_ORG/komalai.git
cd komalai

# Install CUDA-compatible PyTorch (L4 = compute capability 8.9)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install requirements
pip install -r requirements.txt

# Verify GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"
# Should output: NVIDIA L4
```

### 3. GCS Authentication
```bash
gcloud auth application-default login
```

---

## Pipeline Steps

### Step 1: Region Extraction
Extract body regions from raw images.

```bash
python extract_regions.py \
  --input_csv gs://komal-vision/raw/raw_list.csv \
  --output_prefix gs://komal-vision/autolabeled/v1
```

**Flags:**
- `--resume`: Resume interrupted job
- `--dry-run`: Validate without processing
- `--no-densepose`: Use MediaPipe only (faster, less accurate)

**Runtime:** ~2 hours for 10,000 images

### Step 2: Human Review
Review low-confidence predictions (< 0.85) in annotation UI.
See `ANNOTATION_UI_SPEC.md` for UI design.

### Step 3: Train Upper Model
```bash
python agent_runner.py train-upper \
  --train-csv gs://komal-vision/train/labels.csv \
  --val-csv gs://komal-vision/val/labels.csv \
  --out-dir models/ \
  --epochs 8 \
  --freeze-epochs 2
```

**Runtime:** ~1 hour

### Step 4: Train Lower Model
```bash
python agent_runner.py train-lower \
  --train-csv gs://komal-vision/train/labels.csv \
  --val-csv gs://komal-vision/val/labels.csv \
  --out-dir models/ \
  --epochs 8 \
  --freeze-epochs 2
```

**Runtime:** ~1 hour

### Step 5: Train Fusion Model
```bash
python agent_runner.py train-fusion \
  --upper-model models/upper_best.pt \
  --lower-model models/lower_best.pt \
  --train-csv gs://komal-vision/train/labels.csv \
  --val-csv gs://komal-vision/val/labels.csv \
  --out-dir models/
```

**Runtime:** ~10 minutes

### Step 6: Evaluate
```bash
python agent_runner.py eval \
  --test-csv gs://komal-vision/test/labels.csv \
  --upper-model models/upper_best.pt \
  --lower-model models/lower_best.pt \
  --fusion-model models/fusion_xgb.json \
  --output-dir eval_results/ \
  --stratified \
  --gradcam
```

### Step 7: Export to ONNX
```bash
python agent_runner.py export \
  --upper-model models/upper_best.pt \
  --lower-model models/lower_best.pt \
  --fusion-model models/fusion_xgb.json \
  --output-dir onnx_models/ \
  --quantize
```

---

## Cost Estimation (₹1L budget, 20 days)

| Task | GPU Hours | Cost (₹) |
|------|-----------|----------|
| Extraction (10k images) | 2 | 360 |
| Train Upper | 1 | 180 |
| Train Lower | 1 | 180 |
| Train Fusion | 0.2 | 36 |
| Hyperparameter Search (10 trials) | 6 | 1,080 |
| Evaluation | 0.5 | 90 |
| **Total per iteration** | **~11** | **~2,000** |

With ₹1L budget: ~50 full iterations possible.

**Budget Mode:** Add `--budget-mode` to use smaller ViT (vit_small) for 2× speed, ~20% quality tradeoff.

---

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python train.py upper train.csv val.csv models/ --batch-size 32

# Or use gradient accumulation
python train.py upper train.csv val.csv models/ --batch-size 32 --grad-accum 2
```

### GCS Permission Denied
```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

### DensePose Not Available
DensePose requires Detectron2. Install manually:
```bash
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

Or use MediaPipe fallback:
```bash
python extract_regions.py --no-densepose ...
```

### Training Hangs
Check GPU utilization:
```bash
nvidia-smi -l 1
```

If GPU is at 0%, check data loading:
```bash
python train.py upper train.csv val.csv models/ --workers 0
```

### Resume Interrupted Training
```bash
python train.py upper train.csv val.csv models/ \
  --resume models/upper_step1500.pt
```

---

## Key Metrics to Monitor

| Metric | Target | Critical Threshold |
|--------|--------|-------------------|
| Accuracy | > 0.85 | < 0.75 |
| FP Rate (L2→L3) | < 0.10 | > 0.20 |
| FN Rate (L4+) | < 0.05 | > 0.15 |
| FN Rate (L5) | < 0.02 | > 0.10 |

---

## File Structure

```
komalai/
├── extract_regions.py    # Region extraction pipeline
├── train.py              # Model training
├── fusion_model.py       # XGBoost fusion
├── eval_revealing.py     # Evaluation & metrics
├── infer.py              # Inference engine
├── agent_runner.py       # CLI orchestration
├── autolabel.py          # Simple autolabeling (legacy)
├── requirements.txt      # Dependencies
├── ANNOTATION_UI_SPEC.md # UI specification
└── QUICKSTART.md         # This file
```

---

## Slack Notifications
Add Slack webhook for alerts:
```bash
python agent_runner.py train-upper \
  --train-csv train.csv \
  --val-csv val.csv \
  --slack-webhook https://hooks.slack.com/services/XXX/YYY/ZZZ
```

Notifications sent for:
- Training complete (with metrics)
- Training failed (with error)
- VM idle warning (before auto-shutdown)
