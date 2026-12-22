# COMP4132 CIFAR-10 Dilation & Knowledge Distillation

Controlled comparison of two CIFAR-10 student CNN architectures (**ControlCNN** vs. **ModifiedCNN**) at fixed capacity (**242,474 trainable parameters**) across three supervision conditions (**hard_labels**, **resnet18_kd**, **clip_kd**) on CPU.

## Project Structure & Key Artifacts

- `configs/experiment.json`: Centralized experiment contract (seeds, parameter target, training defaults, KD hyperparameters, teacher paths, CSV paths).
- `models.py`: Defines `ControlCNN` (dilation=1) and `ModifiedCNN` (dilation=2, padding=2 on stride=1 convs), `build_model()`, `count_trainable_params()`, and `layer_param_breakdown()`.
- `make_splits.py` & `splits/cifar10_splits.json`: Generates and locks the deterministic CIFAR-10 split (`split_id=f24aa59b8c16`, `2,500` student train, `5,000` validation, zero overlap).
- `train_student.py`: Trains student models with identical initial weights per `(arch, seed)` from `artifacts/init_weights/`, supports hard-label and cached-logit KD (`T=4.0`, `alpha=0.5`), validates teacher files (`--verify-teacher`), and appends metadata/metrics to `results/runs.csv`.
- `verify_setup.py`: Pre-flight checks for model parity, split integrity, and cached teacher scores (`--check-teachers`).
- `summarize_results.py`: Filters, deduplicates, summarizes `val_acc`/`test_acc`/`wall_sec` (`mean ± std`), writes `results/runs_clean.csv`, and lists missing `(arch, condition, seed)` runs.
- `results/runs.csv`: Active experiment log (legacy depthwise runs are archived separately in `results/runs_legacy_depthwise.csv`).

## Architecture Parity

Both architectures share identical layer counts and trainable parameter breakdowns:

| Arch | Conv Params | BN Params | FC Params | Total Trainable Params | Key Difference |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `control` | 240,480 | 704 | 1,290 | 242,474 | `dilation=1` on stride=1 convs |
| `modified` | 240,480 | 704 | 1,290 | 242,474 | `dilation=2, padding=2` on stride=1 convs |

## Current Baseline (2-Epoch Smoke Test)

Seeds `[7, 42, 333]`, `2,500` student train samples, `params=242474`:

- `control` (`hard_labels`): `30.95 ± 4.87%` val, `31.42 ± 4.12%` test, `6.76s` mean wall time
- `modified` (`hard_labels`): `30.08 ± 1.60%` val, `31.30 ± 1.66%` test, `7.45s` mean wall time
- Status: 12 KD runs (`resnet18_kd` and `clip_kd` × `control`, `modified` × `[7, 42, 333]`) are pending cached teacher logits.

## Classmate Handoff (Teacher Files)

Drop pre-softmax teacher logits aligned to `splits/cifar10_splits.json["student_train"]` with shape `(2500, 10)`, `float32`, finite values:

- `artifacts/teachers/resnet18_student_train_logits.pt` (or `.npy` fallback)
- `artifacts/teachers/clip_student_train_logits.pt` (or `.npy` fallback)

Optional reproducibility additions: teacher-generation scripts/notebooks and `artifacts/teachers/teachers_meta.json` (validation top-1 accuracies, CLIP prompt templates).

## Reproduction Commands (CPU)

1. Verify model parity and locked split:
   ```powershell
   python .\models.py
   python .\make_splits.py
   python .\verify_setup.py
