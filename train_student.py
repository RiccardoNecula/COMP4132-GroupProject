from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
import uuid

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from models import build_model, count_trainable_params


CSV_FIELDS = [
    "run_id",
    "timestamp",
    "split_id",
    "arch",
    "condition",
    "seed",
    "epochs",
    "batch_size",
    "lr",
    "temperature",
    "alpha",
    "params",
    "student_train_n",
    "val_acc",
    "test_acc",
    "wall_sec",
    "teacher_scores",
    "teacher_sha256",
]


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_teacher_scores(path: Path, expected_n: int) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Teacher scores file not found: {path}")
    if path.suffix.lower() == ".pt":
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            for key in ("logits", "scores", "student_train_logits", "train_logits"):
                if key in obj:
                    obj = obj[key]
                    break
        scores = torch.as_tensor(obj, dtype=torch.float32)
    elif path.suffix.lower() == ".npy":
        import numpy as np

        scores = torch.from_numpy(np.load(path)).float()
    else:
        raise ValueError(f"Unsupported teacher scores format: {path.suffix}")

    if scores.ndim != 2 or scores.shape[0] != expected_n or scores.shape[1] != 10:
        raise ValueError(
            f"Teacher scores shape mismatch: got {tuple(scores.shape)}, expected ({expected_n}, 10)"
        )
    if not torch.isfinite(scores).all():
        raise ValueError(f"Teacher scores contain NaN or Inf values: {path}")
    return scores


class IndexedSubsetWithScores(Dataset):
    """Wraps a dataset subset to also return aligned teacher scores (if provided)."""

    def __init__(self, base: Dataset, indices: list[int], scores: torch.Tensor | None) -> None:
        self.base = base
        self.indices = indices
        self.scores = scores

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int):
        img, label = self.base[self.indices[pos]]
        if self.scores is None:
            return img, label
        return img, label, self.scores[pos]


def get_cifar10_splits(
    data_dir: Path,
    split_file: Path,
) -> tuple[Dataset, Dataset, Dataset, list[int], str]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    train_full = datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=transform)
    test_full = datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=transform)

    if split_file is None or not split_file.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_file}. Run 'python make_splits.py' first."
        )
    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    train_idx = list(split_data["student_train"])
    val_idx = list(split_data["val"])
    split_id = str(split_data.get("split_id", "unknown"))

    if not train_idx or not val_idx:
        raise ValueError("Split file has empty student_train or val indices.")
    if set(train_idx) & set(val_idx):
        raise ValueError("Split file has overlapping student_train and val indices.")

    return train_full, Subset(train_full, val_idx), test_full, train_idx, split_id


def load_or_create_init_weights(
    model: nn.Module,
    arch: str,
    seed: int,
    init_dir: Path,
) -> Path:
    init_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = init_dir / f"{arch}_seed{seed}.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
    else:
        set_seed(seed)
        model_init = build_model(arch)
        state = model_init.state_dict()
        torch.save(state, ckpt_path)
        model.load_state_dict(state)
    return ckpt_path


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        preds = model(imgs).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))
    return 100.0 * correct / max(total, 1)


def append_csv(csv_path: Path, row: dict[str, object]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    pre_args, _ = pre_parser.parse_known_args()
    cfg = load_config(pre_args.config)

    ds_cfg = cfg.get("dataset", {})
    tr_cfg = cfg.get("training", {})
    kd_cfg = cfg.get("distillation", {})
    mdl_cfg = cfg.get("models", {})
    log_cfg = cfg.get("logging", {})

    parser = argparse.ArgumentParser(
        description="Train COMP4132 student CNN.",
        parents=[pre_parser],
    )
    parser.add_argument("--arch", choices=("control", "modified"), default="control")
    parser.add_argument("--condition", type=str, default="hard_labels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=int(tr_cfg.get("epochs_final", 30)))
    parser.add_argument("--batch-size", type=int, default=int(tr_cfg.get("batch_size", 128)))
    parser.add_argument("--lr", type=float, default=float(tr_cfg.get("lr", 1e-3)))
    parser.add_argument("--temperature", type=float, default=float(kd_cfg.get("temperature", 4.0)))
    parser.add_argument("--alpha", type=float, default=float(kd_cfg.get("alpha", 0.5)))
    parser.add_argument("--teacher-scores", type=str, default="")
    parser.add_argument("--data-dir", type=Path, default=Path(ds_cfg.get("data_dir", "data")))
    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path(ds_cfg.get("split_file", "splits/cifar10_splits.json")),
    )
    parser.add_argument(
        "--init-dir",
        type=Path,
        default=Path(mdl_cfg.get("init_weights_dir", "artifacts/init_weights")),
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=Path(log_cfg.get("results_csv", "results/runs.csv")),
    )
    parser.add_argument(
        "--verify-teacher",
        action="store_true",
        help="Validate teacher file and exit without training.",
    )
    args = parser.parse_args()

    # Auto-resolve teacher_scores from config if omitted for a KD condition
    if not args.teacher_scores and args.condition != "hard_labels":
        cond_spec = kd_cfg.get("conditions", {}).get(args.condition, {})
        candidate = cond_spec.get("teacher_scores", "")
        if candidate and Path(candidate).exists():
            args.teacher_scores = candidate
        elif cond_spec.get("fallback_npy"):
            args.teacher_scores = cond_spec["fallback_npy"]
        elif candidate:
            args.teacher_scores = candidate

    return args


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.condition != "hard_labels" and not args.teacher_scores:
        raise ValueError("--teacher-scores is required when --condition is not 'hard_labels'.")

    set_seed(args.seed)
    train_full, val_ds, test_ds, train_idx, split_id = get_cifar10_splits(
        data_dir=args.data_dir,
        split_file=args.split_file,
    )

    teacher_scores: torch.Tensor | None = None
    teacher_sha = ""
    if args.teacher_scores:
        t_path = Path(args.teacher_scores)
        teacher_scores = load_teacher_scores(t_path, len(train_idx))
        teacher_sha = file_sha256(t_path)

    if args.verify_teacher:
        if teacher_scores is None:
            raise ValueError("--verify-teacher requires --teacher-scores.")
        print(
            f"Teacher verification passed: {args.teacher_scores} "
            f"(sha256={teacher_sha}, shape={tuple(teacher_scores.shape)})"
        )
        return

    train_ds = IndexedSubsetWithScores(train_full, train_idx, teacher_scores)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=gen, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = build_model(args.arch).to(device)
    load_or_create_init_weights(model, args.arch, args.seed, args.init_dir)
    n_params = count_trainable_params(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ce_loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            if teacher_scores is None:
                imgs, labels = batch
                imgs = imgs.to(device)
                labels = labels.to(device)
                logits = model(imgs)
                loss = ce_loss_fn(logits, labels)
            else:
                imgs, labels, t_logits = batch
                imgs = imgs.to(device)
                labels = labels.to(device)
                t_logits = t_logits.to(device)
                s_logits = model(imgs)
                ce_loss = ce_loss_fn(s_logits, labels)
                T = args.temperature
                kd_loss = F.kl_div(
                    F.log_softmax(s_logits / T, dim=1),
                    F.softmax(t_logits / T, dim=1),
                    reduction="batchmean",
                ) * (T * T)
                loss = (1.0 - args.alpha) * ce_loss + args.alpha * kd_loss
            loss.backward()
            optimizer.step()

    wall_sec = time.perf_counter() - t0
    val_acc = evaluate(model, val_loader, device)
    test_acc = evaluate(model, test_loader, device)

    row = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split_id": split_id,
        "arch": args.arch,
        "condition": args.condition,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "temperature": args.temperature if teacher_scores is not None else "",
        "alpha": args.alpha if teacher_scores is not None else "",
        "params": n_params,
        "student_train_n": len(train_idx),
        "val_acc": f"{val_acc:.2f}",
        "test_acc": f"{test_acc:.2f}",
        "wall_sec": f"{wall_sec:.2f}",
        "teacher_scores": args.teacher_scores,
        "teacher_sha256": teacher_sha,
    }
    append_csv(args.results_csv, row)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()


