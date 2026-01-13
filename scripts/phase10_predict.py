import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from faster_whisper import WhisperModel

# Import model class from Phase 6
from phase6_model_and_loader import PauseAwareTransformer


# -----------------------------
# Audio -> transcript + word timestamps (same as Phase 2)
# -----------------------------
def transcribe_with_word_timestamps(model: WhisperModel, audio_path: str, language: Optional[str]):
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=5,
        word_timestamps=True
    )

    words = []
    texts = []
    for seg in segments:
        if getattr(seg, "text", None):
            texts.append(seg.text.strip())

        if getattr(seg, "words", None):
            for w in seg.words:
                word = (w.word or "").strip()
                if not word:
                    continue
                if w.start is None or w.end is None:
                    continue
                words.append({"word": word, "start": float(w.start), "end": float(w.end)})

    return {
        "language": getattr(info, "language", None) or (language or "unknown"),
        "text": " ".join([t for t in texts if t]).strip(),
        "words": words
    }


# -----------------------------
# Pause binning (match Phase 3 settings)
# -----------------------------
MAX_SECONDS = 3.0
BIN_MS = 10
NUM_BINS = int(MAX_SECONDS * 1000 / BIN_MS)  # 300


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def quantize(seconds: float) -> int:
    seconds = clamp(seconds, 0.0, MAX_SECONDS)
    bin_size = BIN_MS / 1000.0
    return int(seconds / bin_size)


def combine_bins(word_dur_bin: int, pause_bin: int, num_bins: int) -> int:
    return word_dur_bin * num_bins + pause_bin


def build_word_level_combined_bins(words: List[Dict[str, Any]]) -> List[int]:
    # Ensure sorted
    words = sorted(words, key=lambda w: float(w.get("start", 0.0)))

    combined = []
    for i, w in enumerate(words):
        start = float(w.get("start", 0.0))
        end = float(w.get("end", start))
        wd = max(0.0, end - start)

        if i < len(words) - 1:
            next_start = float(words[i + 1].get("start", end))
            pause = max(0.0, next_start - end)
        else:
            pause = 0.0

        wd_bin = quantize(wd)
        p_bin = quantize(pause)

        wd_bin = max(0, min(NUM_BINS - 1, wd_bin))
        p_bin = max(0, min(NUM_BINS - 1, p_bin))

        combined.append(combine_bins(wd_bin, p_bin, NUM_BINS))

    return combined


# -----------------------------
# Token -> word alignment (same logic as Phase 4)
# -----------------------------
def map_tokens_to_word_indices(tokenizer, words: List[str], max_length: int):
    wordpieces_per_word = []
    for w in words:
        ids = tokenizer(w, add_special_tokens=False)["input_ids"]
        wordpieces_per_word.append(ids)

    token_to_word = [-1] * max_length
    t_pos = 1  # after [CLS]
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


# -----------------------------
# Pause vocab remap (Phase 4b)
# -----------------------------
def remap_pause_ids(old_ids: torch.Tensor, mapping: Dict[int, int]) -> torch.Tensor:
    # old_ids: [L]
    # mapping: old->new
    old_list = old_ids.tolist()
    new_list = [mapping.get(int(x), 0) for x in old_list]  # unknown -> 0
    return torch.tensor(new_list, dtype=old_ids.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Path to input audio file (.wav/.mp3/.m4a)")
    ap.add_argument("--ckpt", required=True, help="Path to pause-aware checkpoint, e.g. outputs/fold4/best.pt")
    ap.add_argument("--dataset_pt", default="data/datasets/dataset_phase4_compact.pt",
                    help="Used to read pause_vocab_size and remap mapping if present")
    ap.add_argument("--base_model", default="bert-base-uncased")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--whisper_model", default="base", help="tiny/base/small/medium/large-v3 etc.")
    ap.add_argument("--language", default=None, help="e.g. en, or leave None for auto")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load dataset metadata (pause vocab size + optional mapping)
    ds = torch.load(args.dataset_pt, map_location="cpu")
    pause_vocab_size = int(ds["pause_vocab_size"])
    pause_id_mapping = ds.get("pause_id_mapping", None)

    # If you used Phase 4b remap, we need the FULL mapping old->new.
    # Your Phase 4b stored only min/max/new_vocab_size (not the dict).
    # So: we will NOT remap unless you saved the mapping dict.
    # That’s okay because your training used compact ids already in the dataset.
    # For inference, we must replicate the same remap. Easiest is to save a mapping dict.
    #
    # Quick solution now: we rebuild a mapping by reading all unique ids from dataset samples.
    # (Works and matches Phase 4b behaviour.)
    mapping = None
    if "samples" in ds:
        uniq = set()
        for s in ds["samples"]:
            uniq.update(s["pause_bin_ids"].tolist())
        uniq = sorted(uniq)
        mapping = {old: new for new, old in enumerate(uniq)}

    # Load Whisper model
    compute_type = "float16" if device == "cuda" else "int8"
    asr = WhisperModel(args.whisper_model, device=device, compute_type=compute_type)

    # ASR
    asr_out = transcribe_with_word_timestamps(asr, args.audio, args.language)
    text = asr_out["text"]
    words_ts = asr_out["words"]

    if not text:
        raise RuntimeError("Empty transcript. Try a larger whisper model or check audio quality.")
    if len(words_ts) == 0:
        raise RuntimeError("No word timestamps found. Try a larger whisper model or ensure audio is clear.")

    # Build pause bins per word
    combined_bins = build_word_level_combined_bins(words_ts)

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=args.max_length,
        padding="max_length",
        return_tensors="pt"
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # Words list for alignment (from timestamps)
    word_list = [w["word"].strip() for w in words_ts if w.get("word")]
    token_to_word = map_tokens_to_word_indices(tokenizer, word_list, args.max_length)

    pause_ids = torch.zeros(args.max_length, dtype=torch.long)
    for t_pos, w_i in enumerate(token_to_word):
        if w_i is None or w_i < 0 or w_i >= len(combined_bins):
            pause_ids[t_pos] = 0
        else:
            pause_ids[t_pos] = combined_bins[w_i]

    # Remap pause ids to compact vocab (same as Phase 4b)
    if mapping is not None:
        pause_ids = remap_pause_ids(pause_ids, mapping)

    pause_ids = pause_ids.unsqueeze(0).to(device)

    # Load model checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = PauseAwareTransformer(args.base_model, pause_vocab_size).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Predict
    with torch.no_grad():
        logits = model(input_ids, attention_mask, pause_ids)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy().tolist()

    pred = int(torch.argmax(logits, dim=1).item())
    label_name = "AD(1)" if pred == 1 else "HC(0)"

    out = {
        "audio": str(Path(args.audio)).replace("\\", "/"),
        "asr_language": asr_out.get("language"),
        "transcript_preview": text[:300],
        "prob_HC_0": float(probs[0]),
        "prob_AD_1": float(probs[1]),
        "pred_label": pred,
        "pred_label_name": label_name,
        "ckpt": str(Path(args.ckpt)).replace("\\", "/")
    }

    print("\n==================== Phase 10 Prediction ====================")
    print(json.dumps(out, indent=2))

    # Optional: save log
    Path("outputs").mkdir(exist_ok=True)
    log_path = Path("outputs") / "phase10_predictions.jsonl"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")

    print(f"\n[OK] Saved log to: {log_path}")


if __name__ == "__main__":
    main()
