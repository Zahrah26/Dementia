import json
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader

from phase6_model_and_loader import Phase6Config, TensorSampleDataset, build_loaders_for_fold


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


class BertOnlyTransformer(nn.Module):
    """
    Same as PauseAwareTransformer but WITHOUT pause embeddings.
    This is your ablation baseline.
    """
    def __init__(self, base_model_name: str, num_labels: int = 2, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        logits = self.classifier(cls)
        return logits


def run_eval(model, loader, device) -> Tuple[float, float]:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attn)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return float(acc), float(f1)


@dataclass
class TrainCfg:
    fold: int = 1
    epochs: int = 5
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    batch_size: int = 8
    grad_clip: float = 1.0

    base_model: str = "bert-base-uncased"
    dataset_path: str = "data/datasets/dataset_phase4_compact.pt"
    splits_path: str = "data/datasets/splits_phase5.pt"
    out_dir: str = "outputs_ablation_no_pause"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--base_model", default="bert-base-uncased")
    args = ap.parse_args()

    cfg = TrainCfg(
        fold=args.fold,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        base_model=args.base_model,
    )

    out_dir = Path(cfg.out_dir) / f"fold{cfg.fold}"
    ensure_dir(out_dir)

    p6 = Phase6Config(
        dataset_path=cfg.dataset_path,
        splits_path=cfg.splits_path,
        base_model_name=cfg.base_model,
        batch_size=cfg.batch_size
    )
    train_loader, val_loader, _, _ = build_loaders_for_fold(p6, cfg.fold)

    model = BertOnlyTransformer(cfg.base_model).to(cfg.device)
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
            labels = batch["label"].to(cfg.device)

            logits = model(input_ids, attn)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_acc, val_f1 = run_eval(model, val_loader, cfg.device)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc, "val_f1": val_f1})
        print(f"Epoch {epoch}/{cfg.epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {"base_model": cfg.base_model, "state_dict": model.state_dict(), "best_val_f1": best_f1, "epoch": epoch},
                out_dir / "best.pt"
            )

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\n[OK] Fold {cfg.fold} complete. [BEST] val_f1={best_f1:.4f}")
    print(f"[SAVED] {out_dir / 'best.pt'} and {out_dir / 'history.json'}")


if __name__ == "__main__":
    main()
