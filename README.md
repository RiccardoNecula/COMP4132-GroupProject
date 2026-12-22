# COMP4132 Group Project

Research question: Does changing the student architecture affect how much it benefits from knowledge distillation on CIFAR-10 using two teachers (ResNet-18 and zero-shot CLIP ViT-B/32)?

## Repository Structure
- `models.py` — `ControlCNN` (standard 3x3 conv + BatchNorm2d) vs. `ModifiedCNN` (depthwise separable conv + BatchNorm2d) and parameter counter.
- `train_student.py` — Seeded student training loop with matched initial weights per `(arch, seed)`, timing, and CSV logging.
- `splits/` — Saved CIFAR-10 split indices (`json`).
- `artifacts/init_weights/` — Saved initial model weights per `(arch, seed)` (ignored by Git).
- `results/` — Experiment metrics logged to `runs.csv`.

## Quick Start (Smoke Test)
```bash
pip install -r requirements.txt
python models.py
python train_student.py --arch control --condition hard_labels --seed 42 --epochs 2
python train_student.py --arch modified --condition hard_labels --seed 42 --epochs 2
