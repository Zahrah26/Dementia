import os
import json
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from transformers import get_linear_schedule_with_warmup

from phase6_model_and_loader import Phase6Config, PauseAwareTransformer, build_loaders_for_fold


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    dataset_path: str = "data/datasets/dataset_phase4_compact.pt"
    splits_path: str = "data/datasets/splits_phase5.pt"
    base_model: str = "bert-base-uncased"
    fold: int = 1

    epochs: int = 5
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    batch_size: int = 8
    grad_clip: float = 1.0

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "outputs"


def run_eval(model, loader, device) -> Tuple[float, float]:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            pause_ids = batch["pause_bin_ids"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attn, pause_ids)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return float(acc), float(f1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--base_model", default="bert-base-uncased")
    ap.add_argument("--dataset", default="data/datasets/dataset_phase4_compact.pt")
    ap.add_argument("--splits", default="data/datasets/splits_phase5.pt")
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    cfg = TrainConfig(
        fold=args.fold,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        base_model=args.base_model,
        dataset_path=args.dataset,
        splits_path=args.splits,
        out_dir=args.out_dir
    )

    out_dir = Path(cfg.out_dir) / f"fold{cfg.fold}"
    ensure_dir(out_dir)

    # Load loaders + pause vocab size from Phase 6 helper
    p6 = Phase6Config(
        dataset_path=cfg.dataset_path,
        splits_path=cfg.splits_path,
        base_model_name=cfg.base_model,
        batch_size=cfg.batch_size
    )

    train_loader, val_loader, pause_vocab_size, _ = build_loaders_for_fold(p6, cfg.fold)

    # Build model
    model = PauseAwareTransformer(cfg.base_model, pause_vocab_size).to(cfg.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    total_steps = cfg.epochs * len(train_loader)
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_f1 = -1.0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []

        for batch in train_loader:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(cfg.device)
            attn = batch["attention_mask"].to(cfg.device)
            pause_ids = batch["pause_bin_ids"].to(cfg.device)
            labels = batch["label"].to(cfg.device)

            logits = model(input_ids, attn, pause_ids)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimizer.step()
            scheduler.step()

            losses.append(loss.item())

        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_acc, val_f1 = run_eval(model, val_loader, cfg.device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_acc": val_acc,
            "val_f1": val_f1
        }
        history.append(row)

        print(f"Epoch {epoch}/{cfg.epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        # Save best checkpoint
        if val_f1 > best_f1:
            best_f1 = val_f1
            ckpt = {
                "base_model": cfg.base_model,
                "pause_vocab_size": pause_vocab_size,
                "state_dict": model.state_dict(),
                "best_val_f1": best_f1,
                "epoch": epoch
            }
            torch.save(ckpt, out_dir / "best.pt")

    # Save training history
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\n[OK] Fold {cfg.fold} training complete.")
    print(f"[BEST] val_f1={best_f1:.4f}")
    print(f"[SAVED] {out_dir / 'best.pt'} and {out_dir / 'history.json'}")


if __name__ == "__main__":
    main()
