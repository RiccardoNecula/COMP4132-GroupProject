from __future__ import annotations

import argparse
from pathlib import Path
import sys
import pandas as pd

DEFAULT_DEDUP_COLS = [
    "arch",
    "condition",
    "seed",
    "epochs",
    "batch_size",
    "lr",
    "params",
    "student_train_n",
    "teacher_scores",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize results/runs.csv with deduplication.")
    parser.add_argument("--csv", type=Path, default=Path("results/runs.csv"))
    parser.add_argument("--params", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--keep", choices=("last", "first"), default="last")
    parser.add_argument("--strict-unique", action="store_true")
    parser.add_argument("--out-clean-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.csv.exists():
        sys.exit(f"Error: CSV file not found: {args.csv}")
    if args.csv.stat().st_size == 0:
        sys.exit(f"Error: CSV file is empty: {args.csv}")

    df = pd.read_csv(args.csv)
    if df.empty:
        sys.exit(f"Error: CSV file has no rows: {args.csv}")

    if "teacher_scores" in df.columns:
        df["teacher_scores"] = df["teacher_scores"].astype(str).replace("nan", "").str.strip()

    if args.params is not None:
        df = df[df["params"] == args.params]
    if args.epochs is not None:
        df = df[df["epochs"] == args.epochs]
    if args.seeds is not None:
        df = df[df["seed"].isin(args.seeds)]
    if df.empty:
        sys.exit("Error: No rows match the provided filters.")

    if "run_id" in df.columns:
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp", kind="mergesort")
        df = df.drop_duplicates(subset=["run_id"], keep=args.keep)

    key_cols = [c for c in DEFAULT_DEDUP_COLS if c in df.columns]
    if args.strict_unique and df.duplicated(subset=key_cols).any():
        sys.exit("Error: duplicate configurations found under --strict-unique.")
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", kind="mergesort")
    df = df.drop_duplicates(subset=key_cols, keep=args.keep).reset_index(drop=True)

    if args.out_clean_csv is not None:
        args.out_clean_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_clean_csv, index=False)

    grouped = (
        df.groupby(["arch", "condition", "params", "epochs"], dropna=False)
        .agg(
            n_runs=("seed", "count"),
            val_mean=("val_acc", "mean"),
            val_std=("val_acc", "std"),
            test_mean=("test_acc", "mean"),
            test_std=("test_acc", "std"),
            wall_mean=("wall_sec", "mean"),
        )
        .reset_index()
    )
    print(grouped.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    expected_arches = ["control", "modified"]
    expected_conds = ["hard_labels", "resnet18_kd", "clip_kd"]
    expected_seeds = args.seeds or [7, 42, 333]
    present = set(zip(df["arch"], df["condition"], df["seed"]))
    missing = [
        (a, c, s)
        for a in expected_arches
        for c in expected_conds
        for s in expected_seeds
        if (a, c, s) not in present
    ]
    if missing:
        print(f"\nMissing runs ({len(missing)}):")
        for a, c, s in missing:
            print(f"  - {a} | {c} | seed={s}")


if __name__ == "__main__":
    main()

