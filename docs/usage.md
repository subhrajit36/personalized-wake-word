# Usage Guide

## 1. Run Official KPI Evaluation

Measures all 8 PS4 KPIs against the validation set:

```bash
python src/evaluate.py \
    --checkpoint src/checkpoints/pcov_kws_finetuned.pth \
    --val_manifest data/manifests/val_manifest.json \
    --musan_dir data/raw/musan \
    --out_csv results/kpi_evaluation.csv \
    --out_md results/kpi_evaluation.md
```

Outputs:
- `results/kpi_evaluation.csv` — raw numbers
- `results/kpi_evaluation.md` — copy-ready for reports

## 2. Live Microphone Demo

Runs the full streaming pipeline — ring buffer + sliding window + dual gate:

```bash
python src/mic_demo.py --checkpoint src/checkpoints/pcov_kws_finetuned.pth
```

Each run starts with enrollment: say "Hey Galaxy" 5 times when prompted. The voice
profile is kept in memory only, so you enroll again on the next run. The demo then listens:

- **Enrolled speaker** says "Hey Galaxy": KWS and SV both pass → 🟢 ACCESS GRANTED
- **Anyone else** says "Hey Galaxy": KWS passes, SV should reject → 🔴 SPOOF REJECTED

## 3. Fine-Tune for Your Voice

Personalize the KWS head to your own voice (head-only, ~45 min on GPU):

```bash
# These scripts use Kaggle paths and speaker names set at the top of each file; edit them first.
# Step 1: Record your clips and point INPUT_DIRS in augment_real.py at them
# Step 2: Augment
python src/data/augment_real.py

# Step 3: Build fine-tune manifest
python src/data/build_finetune_manifest.py

# Step 4: Fine-tune KWS head only
python src/tune_kws.py
```

Output: `FT_CKPT` in `tune_kws.py`

## 4. Train From Scratch

Full 50-epoch training (requires ~16 hours on T4 GPU):

```bash
python src/train.py
```

See `src/notebook/01_PCOV_KWS_Base_Training.ipynb` for the Kaggle version
with dataset download cells and session-resume logic.

## 5. Stage 0 Input Guard (standalone)

```python
# run from src/
from stage_zero import check_stage_zero
import numpy as np

audio = np.zeros(16000)  # 1s of silence
result = check_stage_zero(audio)
# False — silence detected, inference skipped
```

## Configuration

Key thresholds (edit in respective files):

| Parameter | Default | File | Effect |
|---|---|---|---|
| `KWS_THRESHOLD` | 0.85 | `mic_demo.py` | Min WakeWord confidence to trigger |
| `SV_THRESHOLD` | 0.82 | `mic_demo.py` | Min cosine similarity for speaker match |
| `SILENCE_RMS_THRESHOLD` | 0.001 | `stage_zero.py` | Lower if soft speech rejected |
