# COMP4132 CIFAR-10 Dilation & Knowledge Distillation

Controlled comparison of two compact CIFAR-10 student CNN architectures (**ControlCNN** vs. **ModifiedCNN**) at fixed capacity (**242,474 trainable parameters**) across three supervision conditions (**`hard_labels`**, **`resnet18_kd`**, **`clip_kd`**) on CPU.

## Key Takeaway

We **reject** the original hypothesis that receptive-field dilation amplifies knowledge distillation gains ($\Delta_{\text{KD}}$). `ControlCNN` gains more from both `resnet18_kd` (`+7.70 pp`) and `clip_kd` (`+3.81 pp`) than `ModifiedCNN` (`+2.11 pp` and `-0.92 pp`). Instead, dilation primarily raises and stabilizes the `hard_labels` baseline (`52.68 ± 2.52%` vs. `46.45 ± 7.62%`), leaving less headroom before both architectures plateau around `54–55%`, at a modest runtime overhead (`+7.06%` mean wall-clock time).

---

## Dependencies & Environment

* **OS / Hardware:** Tested on CPU (Windows PowerShell commands shown below; use `/` on macOS/Linux).
* **Python:** 3.10+ recommended
* **Packages:**
  * `torch` and `torchvision` (CIFAR-10 dataset & `ResNet-18` `IMAGENET1K_V1` weights)
  * `open_clip_torch` (`open_clip` `v4.3.0`, OpenAI `ViT-B/32` weights)
  * `numpy`

Install via:

```powershell
# 1. Install dependencies
pip install torch torchvision open-clip-torch numpy

# 2. Verify parity, split, and teacher caches
python .\models.py
python .\make_splits.py
python .\verify_setup.py --check-teachers

# 3. Verify one teacher explicitly (exits without training)
python .\train_student.py --arch control --condition resnet18_kd --seed 7 --teacher-scores artifacts\teachers\resnet18_student_train_logits.pt --verify-teacher

# 4. Run actual 30-epoch CPU training (no --verify-teacher)
python .\train_student.py --arch control --condition resnet18_kd --seed 7 --epochs 30 --teacher-scores artifacts\teachers\resnet18_student_train_logits.pt
python .\train_student.py --arch modified --condition resnet18_kd --seed 7 --epochs 30 --teacher-scores artifacts\teachers\resnet18_student_train_logits.pt

# 5. Summarize and write results/runs_clean.csv
python .\summarize_results.py --out-clean-csv results\runs_clean.csv
```

---

## Project Structure & Key Artifacts

* `configs/experiment.json`: Centralized experiment contract (seeds, parameter target, training defaults, KD hyperparameters `T=4.0`, `alpha=0.5`, teacher paths, CSV paths).
* `models.py`: Defines `ControlCNN` (`dilation=1, padding=1`) and `ModifiedCNN` (`dilation=2, padding=2` on stride-1 convs), `build_model()`, `count_trainable_params()`, and `layer_param_breakdown()`.
* `make_splits.py` & `splits/cifar10_splits.json`: Generates and locks the deterministic CIFAR-10 split (`split_id=f24aa59b8c16`).
* `train_student.py`: Trains student models from identical initial weights per `(arch, seed)` in `artifacts/init_weights/`, supports hard-label and cached-logit KD, validates teacher files (`--verify-teacher`), and appends metrics to `results/runs.csv`.
* `verify_setup.py`: Pre-flight checks for model parity, split integrity, and cached teacher scores (`--check-teachers`).
* `summarize_results.py`: Deduplicates runs, computes `val_acc`, `test_acc`, and `wall_sec` (`mean ± std`), writes `results/runs_clean.csv`, and lists any missing `(arch, condition, seed)` runs.
* `results/runs.csv` / `results/runs_clean.csv`: Active experiment logs for all 18 runs (`2 architectures × 3 conditions × 3 seeds`). Legacy depthwise runs are archived in `results/runs_legacy_depthwise.csv`.

---

## Data, Checkpoints, Splits, and Seeds

* **Dataset:** CIFAR-10 (`32×32` RGB images, 10 classes; evaluated on the standard `10,000`-image test set).
* **Split Identifier:** `split_id=f24aa59b8c16` (`splits/cifar10_splits.json`)
  * Student training split: `2,500` images (zero overlap with validation)
  * Validation split: `5,000` images
  * Test split: `10,000` images
* **Random Seeds:** `[7, 42, 333]` (shared initial weights loaded per `(arch, seed)` from `artifacts/init_weights/`).
* **Training Budget:** `30` epochs (`600` updates, `20` batches/epoch), Adam optimizer (`lr=1e-3`), batch size `128`, `num_workers=0`, KD hyperparameters `T=4.0`, `alpha=0.5`.
* **Teacher Checkpoints (pre-softmax logits cached with shape `(2500, 10)`, `float32`, finite values):**
  * **`resnet18_kd`** (`artifacts/teachers/resnet18_student_train_logits.pt`): Frozen `ResNet-18` backbone using official `torchvision` `IMAGENET1K_V1` weights with a 10-class linear head trained for `100` epochs (`lr=1e-3`, weight decay `0.01`, seed `0`) on the same `2,500` labeled student training images. Validation top-1: `80.5%`; train-split argmax agreement: `100.0%`; mean max prob at `T=4`: `0.62`.
  * **`clip_kd`** (`artifacts/teachers/clip_student_train_logits.pt`): Zero-shot `CLIP (ViT-B/32)` loaded with original OpenAI weights via `open_clip` (`v4.3.0`), using fixed class prompts (`"a photo of a <class>."`) and logit scale `100`. No CIFAR-10 labels used. Validation top-1: `87.9%`; train-split argmax agreement: `88.7%`; mean max prob at `T=4`: `0.31`.

---

## Architecture Parity

Both architectures share identical layer counts and trainable parameter breakdowns (\~`62.2M` MACs/image):

| Arch | Conv Params | BN Params | FC Params | Total Trainable Params | Stride-1 Conv Config | Receptive Field |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `control` | 240,480 | 704 | 1,290 | 242,474 | `dilation=1, padding=1` | `13×13` |
| `modified` | 240,480 | 704 | 1,290 | 242,474 | `dilation=2, padding=2` | `23×23` |

---

## Final Results (30 Epochs, 3 Seeds: 7, 42, 333)

### Main Comparison (`mean ± std`)

| Arch | Condition | Val Acc (%) | Test Acc (%) | $\Delta_{\text{KD}}$ Test (pp) | Mean Wall Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `control` | `hard_labels` | `46.18 ± 6.26` | `46.45 ± 7.62` | `---` | `100.66` |
| `control` | `resnet18_kd` | `54.67 ± 5.08` | `54.15 ± 4.84` | **`+7.70`** | `95.35` |
| `control` | `clip_kd` | `50.66 ± 6.08` | `50.26 ± 5.30` | **`+3.81`** | `104.76` |
| `modified` | `hard_labels` | `52.11 ± 2.12` | `52.68 ± 2.52` | `---` | `107.38` |
| `modified` | `resnet18_kd` | `54.66 ± 3.57` | `54.79 ± 4.08` | **`+2.11`** | `107.75` |
| `modified` | `clip_kd` | `51.85 ± 4.21` | `51.76 ± 4.70` | **`-0.92`** | `106.86` |

### Seed-Level Test Accuracy Dispersion

| Arch | Condition | Min (%) | Max (%) | Range (pp) | Mean (%) | Std (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `control` | `hard_labels` | `41.33` | `55.21` | `13.88` | `46.45` | `7.62` |
| `control` | `resnet18_kd` | `49.26` | `58.94` | `9.68` | `54.15` | `4.84` |
| `control` | `clip_kd` | `45.00` | `55.59` | `10.59` | `50.26` | `5.30` |
| `modified` | `hard_labels` | `49.94` | `54.91` | `4.97` | `52.68` | `2.52` |
| `modified` | `resnet18_kd` | `50.61` | `58.77` | `8.16` | `54.79` | `4.08` |
| `modified` | `clip_kd` | `48.38` | `57.12` | `8.74` | `51.76` | `4.70` |

> **Per-run logs:** All 18 individual `(arch, condition, seed)` rows are recorded in `results/runs_clean.csv` (and raw append log `results/runs.csv`). Notably, `seed 42` averaged `47.66%` across all six configs vs. `52.93%` (`seed 7`) and `54.44%` (`seed 333`).

---

## Reproducing a Main Comparison on CPU

The steps below allow a teammate who did not set up the original run to reproduce the `control` vs. `modified` comparison with `resnet18_kd` on CPU (\~6 minutes total for 2 runs × 30 epochs, or \~18 minutes for all 6 `resnet18_kd` runs across 3 seeds).

### 1. Verify model parity, split ID, and teacher logits

```powershell
python .\models.py
python .\make_splits.py
python .\verify_setup.py --check-teachers
```

Expected: both models report `242,474` trainable parameters, split ID is `f24aa59b8c16`, and teacher logit files pass shape `(2500, 10)` and finite-value checks.

### 2. Run one main comparison (`control` vs. `modified` under `resnet18_kd`, seed `7`)

```powershell
# Optional pre-check (exits without training)
python .\train_student.py --arch control --condition resnet18_kd --seed 7 --teacher-scores artifacts\teachers\resnet18_student_train_logits.pt --verify-teacher

# Actual 30-epoch CPU training runs
python .\train_student.py --arch control --condition resnet18_kd --seed 7 --epochs 30 --teacher-scores artifacts\teachers\resnet18_student_train_logits.pt
python .\train_student.py --arch modified --condition resnet18_kd --seed 7 --epochs 30 --teacher-scores artifacts\teachers\resnet18_student_train_logits.pt
```

*(Optional: swap `--condition` to `hard_labels` or `clip_kd`, and repeat for `--seed 42` and `--seed 333` to rebuild the full 18-run matrix.)*

### 3. Summarize and check for missing runs

```powershell
python .\summarize_results.py
```

This updates `results/runs_clean.csv`, prints `mean ± std` for `val_acc`, `test_acc`, and `wall_sec`, and lists any incomplete `(arch, condition, seed)` entries.