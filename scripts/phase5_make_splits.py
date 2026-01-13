import argparse
from pathlib import Path
import torch
import numpy as np
from sklearn.model_selection import GroupKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/datasets/dataset_phase4_compact.pt")
    ap.add_argument("--out", default="data/datasets/splits_phase5.pt")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    d = torch.load(inp, map_location="cpu")
    samples = d["samples"]

    labels = np.array([s["label"] for s in samples])
    groups = np.array([s["speaker_id"] for s in samples])

    gkf = GroupKFold(n_splits=args.folds)

    splits = []
    for fold, (train_idx, val_idx) in enumerate(gkf.split(np.zeros(len(samples)), labels, groups), start=1):
        splits.append({
            "fold": fold,
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
        })

    torch.save({
        "inp_dataset": str(inp).replace("\\", "/"),
        "folds": args.folds,
        "splits": splits
    }, out)

    print(f"[OK] Saved splits: {out}")
    print(f"[INFO] folds={args.folds}, samples={len(samples)}")
    # quick leakage check
    for sp in splits:
        tr_speakers = set(groups[sp["train_idx"]])
        va_speakers = set(groups[sp["val_idx"]])
        inter = tr_speakers.intersection(va_speakers)
        print(f"Fold {sp['fold']}: train={len(sp['train_idx'])}, val={len(sp['val_idx'])}, speaker_overlap={len(inter)}")


if __name__ == "__main__":
    main()
