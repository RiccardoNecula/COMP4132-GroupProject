"""Helpers shared by the two teacher scripts."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_split(path: Path) -> tuple[list[int], list[int], str]:
    s = json.loads(path.read_text(encoding="utf-8"))
    return s["student_train"], s["val"], s["split_id"]


@torch.no_grad()
def encode(fn, data, indices, batch_size, device, name) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fn over data[indices] in the given order (no shuffle)."""
    if list(data.classes) != CLASSES:
        raise ValueError(f"Unexpected class order: {data.classes}")
    loader = DataLoader(Subset(data, indices), batch_size=batch_size, shuffle=False, num_workers=0)
    feats, labels = [], []
    for i, (x, y) in enumerate(loader, 1):
        feats.append(fn(x.to(device)).float().cpu())
        labels.append(y)
        if i % 10 == 0 or i == len(loader):
            print(f"\r{name}: batch {i}/{len(loader)}", end="", flush=True)
    print()
    return torch.cat(feats), torch.cat(labels)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return 100.0 * (logits.argmax(1) == labels).float().mean().item()


def save_teacher(name, out: Path, logits, labels, val_acc, split_id, info: dict) -> None:
    logits = logits.detach().float().contiguous().clone()
    train_acc = accuracy(logits, labels)
    if logits.shape != (len(labels), 10) or not torch.isfinite(logits).all():
        raise ValueError("Bad logits: wrong shape or NaN/Inf")
    print(f"{name}: val accuracy {val_acc:.2f}% | student_train accuracy {train_acc:.2f}%")
    if min(train_acc, val_acc) < 50:
        raise ValueError("Teacher accuracy below 50%: something is wrong, file NOT saved.")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits, out)

    meta_path = out.parent / "teachers_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta[name] = {
        **info,
        "file": out.as_posix(),
        "split_id": split_id,
        "val_top1": round(val_acc, 2),
        "student_train_top1": round(train_acc, 2),
        "mean_max_prob_T1": round(F.softmax(logits, 1).max(1).values.mean().item(), 4),
        "mean_max_prob_T4": round(F.softmax(logits / 4, 1).max(1).values.mean().item(), 4),
        "torch_version": torch.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out} and {meta_path}")
