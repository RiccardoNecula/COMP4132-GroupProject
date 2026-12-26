"""Launch the tuning grid or the final runs through train_student.py.

  python run_experiments.py tune  --epochs 30
  python run_experiments.py final --epochs 30 --temperature 4 --alpha 0.5 [--with-baseline]

tune:  both architectures x both teachers x T x alpha, with a separate seed, written
       to results/tuning.csv. The setting is picked on mean VALIDATION accuracy only.
final: 12 distilled runs (18 with --with-baseline), appended to results/runs.csv.
Runs already in the CSV with the same settings are skipped, so it can be restarted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess
import sys

from train_student import file_sha256

TEACHERS = {
    "resnet18_kd": "artifacts/teachers/resnet18_student_train_logits.pt",
    "clip_kd": "artifacts/teachers/clip_student_train_logits.pt",
}
ARCHS = ("control", "modified")
SEEDS = (7, 42, 333)
TUNE_SEED = 0
GRID = [(t, a) for t in (2.0, 4.0) for a in (0.5, 0.9)]


def key(r) -> tuple:
    num = lambda v: "" if v in ("", None) else float(v)
    return (r["arch"], r["condition"], int(r["seed"]), int(r["epochs"]), int(r["batch_size"]),
            float(r["lr"]), num(r["temperature"]), num(r["alpha"]), r["teacher_sha256"])


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("tune", "final"))
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float)
    p.add_argument("--alpha", type=float)
    p.add_argument("--with-baseline", action="store_true")
    args = p.parse_args()

    if args.mode == "final" and (args.temperature is None or args.alpha is None):
        p.error("final needs --temperature and --alpha (use the values chosen by tune)")
    for f in TEACHERS.values():
        if not Path(f).exists():
            sys.exit(f"Missing {f}: run the prepare_*_teacher.py scripts first.")
    sha = {c: file_sha256(Path(f)) for c, f in TEACHERS.items()}

    if args.mode == "tune":
        out = Path("results/tuning.csv")
        jobs = [(a, c, TUNE_SEED, t, al) for t, al in GRID for c in TEACHERS for a in ARCHS]
    else:
        out = Path("results/runs.csv")
        jobs = [(a, c, s, args.temperature, args.alpha) for c in TEACHERS for a in ARCHS for s in SEEDS]
        if args.with_baseline:
            jobs = [(a, "hard_labels", s, "", "") for a in ARCHS for s in SEEDS] + jobs

    keys = [key(dict(arch=a, condition=c, seed=s, epochs=args.epochs, batch_size=args.batch_size,
                     lr=args.lr, temperature=t, alpha=al, teacher_sha256=sha.get(c, "")))
            for a, c, s, t, al in jobs]
    done = {key(r) for r in read(out)}
    for i, ((a, c, s, t, al), k) in enumerate(zip(jobs, keys), 1):
        label = f"[{i}/{len(jobs)}] {a} {c} seed={s} T={t} alpha={al}"
        if k in done:
            print(label, "- already done")
            continue
        print(label, flush=True)
        cmd = [sys.executable, "train_student.py", "--arch", a, "--condition", c, "--seed", str(s),
               "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
               "--lr", str(args.lr), "--results-csv", str(out)]
        if c in TEACHERS:
            cmd += ["--teacher-scores", TEACHERS[c], "--temperature", str(t), "--alpha", str(al)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    if args.mode == "tune":
        wanted, vals = set(keys), defaultdict(dict)
        for r in read(out):
            if key(r) in wanted:
                vals[float(r["temperature"]), float(r["alpha"])][key(r)] = float(r["val_acc"])
        means = {k: sum(v.values()) / len(v) for k, v in vals.items()}
        for (t, al), v in sorted(means.items(), key=lambda kv: -kv[1]):
            print(f"T={t} alpha={al}: mean val accuracy {v:.2f}%")
        t, al = max(means, key=means.get)
        print(f"\nBest on validation. Next:\npython run_experiments.py final --epochs {args.epochs} "
              f"--batch-size {args.batch_size} --lr {args.lr} --temperature {t} --alpha {al} --with-baseline")
    else:
        print(f"\nDone. Results are in {out}")


if __name__ == "__main__":
    main()
