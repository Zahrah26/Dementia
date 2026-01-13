import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import torch
from transformers import AutoTokenizer


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def combine_bins(word_dur_bin: int, pause_bin: int, num_bins: int) -> int:
    # Combined id in [0 .. num_bins*num_bins-1]
    return word_dur_bin * num_bins + pause_bin


def map_tokens_to_word_indices(tokenizer, words: List[str], max_length: int):
    """
    Assign each token position to a word index using a sequential wordpiece matching approach.
    Returns:
      token_to_word: length=max_length, values in [-1..len(words)-1]
    """
    # Build wordpieces for each word
    wordpieces_per_word = []
    for w in words:
        ids = tokenizer(w, add_special_tokens=False)["input_ids"]
        wordpieces_per_word.append(ids)

    token_to_word = [-1] * max_length  # default -1 for specials/padding

    # We will tokenize the whole sentence separately outside; here we just allocate sequentially.
    # token positions:
    #   [0] CLS
    #   [1..] wordpieces
    #   [sep_pos] SEP
    # remaining padding
    t_pos = 1
    w_i = 0

    while t_pos < max_length - 1 and w_i < len(wordpieces_per_word):
        wps = wordpieces_per_word[w_i]
        if len(wps) == 0:
            w_i += 1
            continue

        for _ in range(len(wps)):
            if t_pos >= max_length - 1:
                break
            token_to_word[t_pos] = w_i
            t_pos += 1

        w_i += 1

    return token_to_word


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="data/metadata/metadata_asr.csv")
    parser.add_argument("--features_dir", default="data/features")
    parser.add_argument("--out_dir", default="data/datasets")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    meta_path = Path(args.meta)
    features_dir = Path(args.features_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    df = pd.read_csv(meta_path)
    required = {"id", "label", "speaker_id", "json_path"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"{meta_path} must contain columns: {required}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    # From Phase 3 settings:
    max_seconds = 3.0
    bin_ms = 10
    num_bins = int(max_seconds * 1000 / bin_ms)  # 300
    pause_vocab_size = num_bins * num_bins

    samples = []
    skipped = 0

    for _, row in df.iterrows():
        sample_id = str(row["id"])
        label = int(row["label"])
        speaker_id = str(row["speaker_id"])

        feat_path = features_dir / f"{sample_id}_pause.json"
        if not feat_path.exists():
            print(f"[WARN] Missing features for {sample_id}: {feat_path}")
            skipped += 1
            continue

        feats = json.loads(feat_path.read_text(encoding="utf-8"))
        text = feats.get("text", "")
        feature_rows = feats.get("features", [])

        if not text or not feature_rows:
            print(f"[WARN] Empty text/features for {sample_id}")
            skipped += 1
            continue

        # Tokenize full text (BERT will handle truncation/padding)
        enc = tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].squeeze(0)          # [max_length]
        attention_mask = enc["attention_mask"].squeeze(0)

        # Build list of original words (from Phase 3 features)
        words = [str(fr.get("word", "")).strip() for fr in feature_rows]
        words = [w for w in words if w]  # remove empties

        # Build per-word combined bin ids
        combined_bins = []
        for fr in feature_rows:
            wd = int(fr.get("word_dur_bin", 0))
            pb = int(fr.get("pause_bin", 0))
            # Clamp safe
            wd = max(0, min(num_bins - 1, wd))
            pb = max(0, min(num_bins - 1, pb))
            combined_bins.append(combine_bins(wd, pb, num_bins))

        # Map tokens -> word index
        token_to_word = map_tokens_to_word_indices(tokenizer, words, args.max_length)

        pause_bin_ids = torch.zeros(args.max_length, dtype=torch.long)
        for t_pos, w_i in enumerate(token_to_word):
            if w_i is None or w_i < 0 or w_i >= len(combined_bins):
                pause_bin_ids[t_pos] = 0
            else:
                pause_bin_ids[t_pos] = combined_bins[w_i]

        samples.append({
            "id": sample_id,
            "speaker_id": speaker_id,
            "label": label,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pause_bin_ids": pause_bin_ids
        })

    out_path = out_dir / "dataset_phase4.pt"
    torch.save({
        "model_name": args.model_name,
        "max_length": args.max_length,
        "pause_vocab_size": pause_vocab_size,
        "samples": samples
    }, out_path)

    print(f"[OK] Saved dataset: {out_path}")
    print(f"[INFO] samples={len(samples)}, skipped={skipped}")
    print("Next: Phase 5 (train/val split + dataloaders)")

if __name__ == "__main__":
    main()
