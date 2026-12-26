"""Build the ResNet-18 teacher and cache its logits for the student-train split.

ImageNet-pretrained ResNet-18, frozen backbone, new 10-class linear head.
The head is trained on student_train only (default) or on every CIFAR-10
training image outside student_train and val (--train-source rest).
Validation images are used only to report accuracy. Test images are never used.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, models

from teacher_utils import accuracy, encode, load_split, save_teacher


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-source", choices=("student", "rest"), default="student")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--split-file", type=Path, default=Path("splits/cifar10_splits.json"))
    p.add_argument("--out", type=Path, default=Path("artifacts/teachers/resnet18_student_train_logits.pt"))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_idx, val_idx, split_id = load_split(args.split_file)

    weights = models.ResNet18_Weights.IMAGENET1K_V1
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.to(device).eval()
    data = datasets.CIFAR10(str(args.data_dir), train=True, download=True, transform=weights.transforms())

    x_student, y_student = encode(backbone, data, train_idx, args.batch_size, device, "student_train")
    x_val, y_val = encode(backbone, data, val_idx, args.batch_size, device, "val")
    if args.train_source == "student":
        x_fit, y_fit = x_student, y_student
    else:
        used = set(train_idx) | set(val_idx)
        rest = [i for i in range(len(data)) if i not in used]
        x_fit, y_fit = encode(backbone, data, rest, args.batch_size, device, "rest")

    # Standardise features with statistics of the head's training images only.
    mean, std = x_fit.mean(0), x_fit.std(0).clamp_min(1e-6)
    x_fit, x_student, x_val = ((x - mean) / std for x in (x_fit, x_student, x_val))

    head = nn.Linear(x_fit.shape[1], 10)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(args.seed)
    for _ in range(args.epochs):
        for batch in torch.randperm(len(x_fit), generator=gen).split(128):
            opt.zero_grad()
            loss_fn(head(x_fit[batch]), y_fit[batch]).backward()
            opt.step()

    with torch.no_grad():
        logits, val_logits = head(x_student), head(x_val)
    save_teacher("resnet18_kd", args.out, logits, y_student, accuracy(val_logits, y_val), split_id, {
        "model": "torchvision resnet18, IMAGENET1K_V1, frozen backbone + linear head",
        "head_train_source": args.train_source,
        "head_train_n": len(x_fit),
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    })


if __name__ == "__main__":
    main()
