import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_fold_best(outputs_dir: Path, fold: int):
    fold_dir = outputs_dir / f"fold{fold}"
    history_path = fold_dir / "history.json"
    if not history_path.exists():
        raise FileNotFoundError(f"Missing {history_path}")

    history = json.loads(history_path.read_text(encoding="utf-8"))
    # best epoch = max val_f1
    best_row = max(history, key=lambda r: float(r["val_f1"]))
    return {
        "fold": fold,
        "best_epoch": int(best_row["epoch"]),
        "val_acc": float(best_row["val_acc"]),
        "val_f1": float(best_row["val_f1"]),
        "train_loss": float(best_row["train_loss"]),
    }


def mean_std(x):
    x = np.array(x, dtype=float)
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs", help="outputs/ folder containing fold1..fold5")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    outputs_dir = Path(args.outputs)

    rows = []
    for fold in range(1, args.folds + 1):
        rows.append(load_fold_best(outputs_dir, fold))

    df = pd.DataFrame(rows).sort_values("fold")

    acc_mean, acc_std = mean_std(df["val_acc"].tolist())
    f1_mean, f1_std = mean_std(df["val_f1"].tolist())

    # Save table
    out_csv = outputs_dir / "phase8_results_table.csv"
    df.to_csv(out_csv, index=False)

    # Save summary json (useful in report writing)
    summary = {
        "folds": args.folds,
        "metric": {
            "val_acc_mean": acc_mean,
            "val_acc_std": acc_std,
            "val_f1_mean": f1_mean,
            "val_f1_std": f1_std,
        },
        "per_fold": rows
    }
    out_json = outputs_dir / "phase8_cv_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print nicely
    print("\n================ Phase 8: Cross-validation Summary ================")
    print(df.to_string(index=False))
    print("\n---------------- Aggregated metrics (mean ± std) ----------------")
    print(f"val_acc: {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"val_f1 : {f1_mean:.4f} ± {f1_std:.4f}")
    print("\nSaved:")
    print(f" - {out_csv}")
    print(f" - {out_json}")


if __name__ == "__main__":
    main()
