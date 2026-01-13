import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report

from phase6_model_and_loader import Phase6Config, build_loaders_for_fold
from phase6_model_and_loader import PauseAwareTransformer
from phase9a_train_ablation_no_pause import BertOnlyTransformer


def load_pause_model(ckpt_path: Path, base_model: str, pause_vocab_size: int, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = PauseAwareTransformer(base_model, pause_vocab_size).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_no_pause_model(ckpt_path: Path, base_model: str, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = BertOnlyTransformer(base_model).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def eval_pause(model, loader, device):
    preds, labels = [], []
    with torch.no_grad():
        for b in loader:
            input_ids = b["input_ids"].to(device)
            attn = b["attention_mask"].to(device)
            pause_ids = b["pause_bin_ids"].to(device)
            y = b["label"].to(device)

            logits = model(input_ids, attn, pause_ids)
            p = torch.argmax(logits, dim=1)

            preds.extend(p.cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())
    return np.array(labels), np.array(preds)


def eval_no_pause(model, loader, device):
    preds, labels = [], []
    with torch.no_grad():
        for b in loader:
            input_ids = b["input_ids"].to(device)
            attn = b["attention_mask"].to(device)
            y = b["label"].to(device)

            logits = model(input_ids, attn)
            p = torch.argmax(logits, dim=1)

            preds.extend(p.cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())
    return np.array(labels), np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--dataset", default="data/datasets/dataset_phase4_compact.pt")
    ap.add_argument("--splits", default="data/datasets/splits_phase5.pt")
    ap.add_argument("--base_model", default="bert-base-uncased")
    ap.add_argument("--pause_outputs", default="outputs")
    ap.add_argument("--nopause_outputs", default="outputs_ablation_no_pause")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build loaders (we need val loader)
    p6 = Phase6Config(
        dataset_path=args.dataset,
        splits_path=args.splits,
        base_model_name=args.base_model,
        batch_size=16
    )
    _, val_loader, pause_vocab_size, _ = build_loaders_for_fold(p6, args.fold)

    # Load models
    pause_ckpt = Path(args.pause_outputs) / f"fold{args.fold}" / "best.pt"
    nopause_ckpt = Path(args.nopause_outputs) / f"fold{args.fold}" / "best.pt"

    pause_model = load_pause_model(pause_ckpt, args.base_model, pause_vocab_size, device)
    nopause_model = load_no_pause_model(nopause_ckpt, args.base_model, device)

    # Evaluate
    y_true, y_pred_pause = eval_pause(pause_model, val_loader, device)
    _, y_pred_nopause = eval_no_pause(nopause_model, val_loader, device)

    labels = [0, 1]
    target_names = ["HC(0)", "AD(1)"]

    print(f"\n================ Fold {args.fold} ================")

    print("\n--- Pause-aware model ---")
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred_pause, labels=labels))
    print(classification_report(y_true, y_pred_pause, labels=labels, target_names=target_names, zero_division=0))

    print("\n--- No-pause baseline ---")
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred_nopause, labels=labels))
    print(classification_report(y_true, y_pred_nopause, labels=labels, target_names=target_names, zero_division=0))


if __name__ == "__main__":
    main()
