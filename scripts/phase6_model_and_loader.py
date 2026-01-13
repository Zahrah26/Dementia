import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import AutoModel


# -------------------------
# Dataset wrapper (reads tensors already built in Phase 4)
# -------------------------
class TensorSampleDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], indices: List[int]):
        self.samples = samples
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.samples[self.indices[i]]
        return {
            "input_ids": s["input_ids"].long(),
            "attention_mask": s["attention_mask"].long(),
            "pause_bin_ids": s["pause_bin_ids"].long(),
            "label": torch.tensor(int(s["label"]), dtype=torch.long),
        }


# -------------------------
# Model: Pause-aware Transformer
# -------------------------
class PauseAwareTransformer(nn.Module):
    def __init__(self, base_model_name: str, pause_vocab_size: int, num_labels: int = 2, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden = self.encoder.config.hidden_size

        self.pause_embedding = nn.Embedding(pause_vocab_size, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, pause_bin_ids):
        # Get base embeddings
        word_embeds = self.encoder.embeddings.word_embeddings(input_ids)

        # Position embeddings
        position_ids = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0).expand_as(input_ids)
        pos_embeds = self.encoder.embeddings.position_embeddings(position_ids)

        # Token type embeddings (BERT has them; RoBERTa effectively uses zeros)
        if hasattr(self.encoder.embeddings, "token_type_embeddings"):
            token_type_ids = torch.zeros_like(input_ids)
            type_embeds = self.encoder.embeddings.token_type_embeddings(token_type_ids)
        else:
            type_embeds = 0

        # Pause embeddings
        pause_embeds = self.pause_embedding(pause_bin_ids)

        # Combine like: word + position + type + pause
        x = word_embeds + pos_embeds + type_embeds + pause_embeds
        x = self.encoder.embeddings.LayerNorm(x)
        x = self.encoder.embeddings.dropout(x)

        out = self.encoder(inputs_embeds=x, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # CLS
        cls = self.dropout(cls)
        logits = self.classifier(cls)
        return logits


@dataclass
class Phase6Config:
    dataset_path: str = "data/datasets/dataset_phase4_compact.pt"
    splits_path: str = "data/datasets/splits_phase5.pt"
    base_model_name: str = "bert-base-uncased"
    batch_size: int = 8
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_loaders_for_fold(cfg: Phase6Config, fold: int):
    d = torch.load(cfg.dataset_path, map_location="cpu")
    s = torch.load(cfg.splits_path, map_location="cpu")

    samples = d["samples"]
    pause_vocab_size = int(d["pause_vocab_size"])
    max_length = int(d["max_length"])

    split = None
    for sp in s["splits"]:
        if int(sp["fold"]) == int(fold):
            split = sp
            break
    if split is None:
        raise ValueError(f"Fold {fold} not found in {cfg.splits_path}")

    train_ds = TensorSampleDataset(samples, split["train_idx"])
    val_ds = TensorSampleDataset(samples, split["val_idx"])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers
    )

    return train_loader, val_loader, pause_vocab_size, max_length


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--dataset", default="data/datasets/dataset_phase4_compact.pt")
    ap.add_argument("--splits", default="data/datasets/splits_phase5.pt")
    ap.add_argument("--base_model", default="bert-base-uncased")
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    cfg = Phase6Config(
        dataset_path=args.dataset,
        splits_path=args.splits,
        base_model_name=args.base_model,
        batch_size=args.batch_size
    )

    train_loader, val_loader, pause_vocab_size, max_length = build_loaders_for_fold(cfg, args.fold)

    model = PauseAwareTransformer(cfg.base_model_name, pause_vocab_size).to(cfg.device)

    # Quick sanity: one batch forward
    batch = next(iter(train_loader))
    input_ids = batch["input_ids"].to(cfg.device)
    attn = batch["attention_mask"].to(cfg.device)
    pause_ids = batch["pause_bin_ids"].to(cfg.device)

    with torch.no_grad():
        logits = model(input_ids, attn, pause_ids)

    print("[OK] Phase 6 sanity check passed.")
    print("logits shape:", logits.shape)
    print("pause_vocab_size:", pause_vocab_size, "max_length:", max_length)


if __name__ == "__main__":
    main()
