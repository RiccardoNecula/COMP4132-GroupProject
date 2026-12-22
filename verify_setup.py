from __future__ import annotations

import argparse
import json
from pathlib import Path

from models import build_model, count_trainable_params
from train_student import load_teacher_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight checks for COMP4132 repo.")
    parser.add_argument("--check-teachers", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path("configs/experiment.json").read_text(encoding="utf-8"))

    # 1. Model parity
    c = build_model("control")
    m = build_model("modified")
    cp, mp = count_trainable_params(c), count_trainable_params(m)
    exp = int(cfg["models"]["expected_trainable_params"])
    assert cp == mp == exp, f"Param mismatch: control={cp}, modified={mp}, expected={exp}"
    print(f"[OK] Model parity: {cp:,} params each")

    # 2. Split integrity
    split_path = Path(cfg["dataset"]["split_file"])
    assert split_path.exists(), f"Missing {split_path}. Run 'python make_splits.py' first."
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    tr, va = sp["student_train"], sp["val"]
    assert len(set(tr) & set(va)) == 0, "Split overlap detected!"
    print(f"[OK] Split file: {split_path} (id={sp.get('split_id')}, train={len(tr)}, val={len(va)})")

    # 3. Optional teacher files
    if args.check_teachers:
        for cond, spec in cfg["distillation"]["conditions"].items():
            p_str = spec.get("teacher_scores", "")
            if not p_str:
                continue
            p = Path(p_str)
            if not p.exists() and spec.get("fallback_npy"):
                p = Path(spec["fallback_npy"])
            scores = load_teacher_scores(p, len(tr))
            print(f"[OK] Teacher {cond}: {p} shape={tuple(scores.shape)} finiteness=OK")


if __name__ == "__main__":
    main()
