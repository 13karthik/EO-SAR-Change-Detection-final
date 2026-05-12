# EO-SAR Binary Change Detection using Deep Learning

End-to-end PyTorch pipeline for pixel-wise binary change detection from paired pre-event and post-event EO-SAR images. Submitted as part of the GalaxEye Satellite AI Research Intern technical assignment.

**Task:**
```
pre-event image + post-event image → binary change mask
  0 = No Change
  1 = Change
```

---

## Requirements

- Python 3.11
- See `requirements.txt` for all pinned dependencies

---

## Environment Setup

```bash
# Create and activate virtual environment
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install the CUDA-enabled PyTorch wheel for your system from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

---

## Dataset Structure

Place the dataset in the project root. The code supports the provided folder names:

```
.                          ← project root (data-root)
├── train/
│   ├── pre-event/         ← pre-event images (.tif)
│   ├── post-event/        ← post-event images (.tif)
│   └── target/            ← annotation masks (.tif), labels 0–3
├── val/
│   ├── pre-event/
│   ├── post-event/
│   └── target/
└── test/
    ├── pre-event/
    ├── post-event/
    └── target/
```

Files are matched by identical filename across the pre-event, post-event, and target folders.  
Supported formats: `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.bmp`.

---

## Mandatory Label Remapping

The original four-class damage labels are converted to binary before all training and evaluation:

| Original Label | Meaning | Binary Label |
|---:|---|---:|
| 0 | Background | 0 (No Change) |
| 1 | Intact | 0 (No Change) |
| 2 | Damaged | 1 (Change) |
| 3 | Destroyed | 1 (Change) |

Implemented in `dataset.py`; applied consistently across all splits and all metric computation.

---

## Dataset Statistics

After remapping, the dataset is highly imbalanced — IoU and F1 are the meaningful metrics, not accuracy.




| Split | Samples | Change Pixel Ratio | Suggested Positive Weight |
|---|---:|---:|---:|
| Train | 2,781 | 1.57% | 62.7 |
| Val | 334 | 2.20% | 44.4 |
| Test | 77 | 0.75% | 131.5 |

To regenerate dataset statistics and sample visualisations:

```bash
python utils.py --data-root . --output-dir outputs/data_report --image-size 256 --samples 5
```

---

## Training

**Baseline ResNet34 U-Net (from config):**

```bash
python train.py --config config.yaml
```

**Quick CPU smoke test:**

```bash
python train.py --data-root . --epochs 1 --batch-size 2 --image-size 64 \
  --skip-data-analysis --max-train-batches 1 --max-val-batches 1
```

**Siamese U-Net with attention and Focal + Dice loss:**

```bash
python train.py --data-root . --architecture siamese_unet --attention \
  --loss focal_dice --epochs 30 --batch-size 4 --image-size 256 --skip-data-analysis
```

Checkpoints are saved to:
- `outputs/best_model.pth` — best validation IoU
- `outputs/last_model.pth` — last epoch

---

## Evaluation

**Evaluate on validation split:**

```bash
python eval.py --data-root . --checkpoint outputs/best_model.pth --split val
```

**Evaluate on test split:**

```bash
python eval.py --data-root . --checkpoint outputs/best_model.pth --split test
```

Outputs saved to `outputs/eval/`:
- `val_metrics.json` / `test_metrics.json` — IoU, Precision, Recall, F1, confusion matrix
- `prediction_visualizations.png` — sample prediction overlays

Confusion matrix layout:
```
[[TN, FP],
 [FN, TP]]
```

---

## Model Architecture

### Baseline: ResNet34 U-Net

Pre-event and post-event RGB images are concatenated into a 6-channel tensor. A ResNet34 encoder (first conv adapted to 6 channels) extracts multi-scale features; a U-Net decoder with skip connections upsamples back to 256×256. A 1×1 head produces the binary change logit.

### Advanced: Siamese U-Net

Separate ResNet34 encoders process pre-event and post-event images independently. At each encoder scale, features from both branches are fused channel-wise before the decoder. This gives the network an explicit temporal comparison structure rather than treating the two images as one combined input.

---

## Configuration

All hyperparameters are defined in `config.yaml`:

| Parameter | Value |
|---|---|
| Image size | 256 |
| Batch size | 8 |
| Learning rate | 1e-4 |
| Optimizer | Adam |
| Scheduler | ReduceLROnPlateau |
| Loss | BCE + Dice (0.5 / 0.5) |
| Early stopping patience | 5 |
| Max epochs | 30 |
| Seed | 42 |
| Pretrained encoder | false |

`pretrained: false` ensures full reproducibility without external downloads. The code supports `pretrained: true` with ImageNet weights if enabled via `--pretrained`.

---

## Model Weights

The trained checkpoint is included in the final submission ZIP as:

```text
best_model.pth
```

Local project path:

```text
outputs/best_model.pth
```

The checkpoint is not committed to GitHub because it is approximately 100 MB and is excluded by `.gitignore` to avoid repository size and hosting limits.

---

## Results

Metrics computed for the change class (label = 1):

**Reported Metrics — IoU, Precision, and Recall on the provided test split:**

| Metric | Value |
|---|---:|
| IoU | 0.0212 |
| Precision | 0.0219 |
| Recall | 0.4014 |

| Model | Split | Threshold | IoU | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| ResNet34 U-Net (BCE+Dice) | Val | 0.95 | 0.1029 | 0.4910 | 0.1152 | 0.1866 |
| ResNet34 U-Net (BCE+Dice) | Test | 0.90 | 0.0212 | 0.0219 | 0.4014 | 0.0415 |
| ResNet34 U-Net (Focal+Dice) | Test | 0.50 | 0.0128 | 0.0138 | 0.1413 | 0.0252 |

**Validation confusion matrix** (threshold = 0.95):
```
[[5337378, 14393],
 [106603,  13882]]
```

**Test confusion matrix** (threshold = 0.90):
```
[[1080663, 171351],
 [5719,     3835]]
```

---

## Files

| File | Description |
|---|---|
| `dataset.py` | Dataset class: file matching, label remapping, normalisation, augmentation |
| `model.py` | ResNet34 U-Net and Siamese U-Net architectures |
| `utils.py` | Loss functions (BCE+Dice, Focal+Dice), metrics, confusion matrix, dataset stats |
| `train.py` | Training loop, LR scheduling, checkpointing, early stopping |
| `eval.py` | Evaluation script: metrics, confusion matrix, prediction visualisations |
| `config.yaml` | All hyperparameters and experiment settings |
| `requirements.txt` | Pinned Python dependencies |
| `technical_report.pdf` | Full technical report (PDF) |
| `TIME_RESOURCE_LOG.txt` | Time and hardware log |

---

## Citation / References

- [1] Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- [2] He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- [3] Daudt et al., *Fully Convolutional Siamese Networks for Change Detection*, ICIP 2018.
- [4] Chen and Shi, *A Spatial-Temporal Attention-Based Method for Remote Sensing Image Change Detection*, Remote Sensing 2020.
- [5] Bandara and Patel, *A Transformer-Based Siamese Network for Change Detection*, IGARSS 2022.
- [6] Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
- PyTorch and torchvision documentation for ResNet encoder implementation.
