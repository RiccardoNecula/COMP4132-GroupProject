from __future__ import annotations

import hashlib
import json
from pathlib import Path
import torch
from torchvision import datasets


def main() -> None:
    cfg = json.loads(Path("configs/experiment.json").read_text(encoding="utf-8"))
    data_dir = Path(cfg["dataset"]["data_dir"])
    split_path = Path(cfg["dataset"]["split_file"])
    student_train_n = int(cfg["dataset"]["student_train_n"])
    val_n = int(cfg["dataset"]["val_n"])

    train_full = datasets.CIFAR10(root=str(data_dir), train=True, download=True)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(train_full), generator=g).tolist()

    student_train = perm[:student_train_n]
    val = perm[student_train_n : student_train_n + val_n]

    assert len(set(student_train) & set(val)) == 0, "Overlap between student_train and val!"
    payload_bytes = json.dumps({"student_train": student_train, "val": val}).encode("utf-8")
    split_id = hashlib.sha256(payload_bytes).hexdigest()[:12]

    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        json.dumps(
            {
                "split_id": split_id,
                "seed": 0,
                "student_train_n": len(student_train),
                "val_n": len(val),
                "student_train": student_train,
                "val": val,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {split_path} (split_id={split_id}, train={len(student_train)}, val={len(val)})")


if __name__ == "__main__":
    main()

