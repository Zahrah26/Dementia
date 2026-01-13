import os
import json
import argparse
from pathlib import Path

import pandas as pd
import torch
from faster_whisper import WhisperModel


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def transcribe_with_word_timestamps(model: WhisperModel, audio_path: str, language: str | None):
    """
    Returns dict with:
      - language
      - text
      - words: [{"word":..., "start":..., "end":...}, ...]
    """
    segments, info = model.transcribe(
        audio_path,
        language=language,          # None => auto-detect
        beam_size=5,
        word_timestamps=True
    )

    words = []
    texts = []

    for seg in segments:
        # seg.text exists
        if getattr(seg, "text", None):
            texts.append(seg.text.strip())

        # seg.words exists when word_timestamps=True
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="data/metadata/metadata_processed.csv")
    parser.add_argument("--out_cache", default="data/cache")
    parser.add_argument("--out_meta", default="data/metadata/metadata_asr.csv")
    parser.add_argument("--model", default="base")  # tiny/base/small/medium/large-v3 etc.
    parser.add_argument("--language", default=None) # e.g. "en" or leave None
    args = parser.parse_args()

    meta_path = Path(args.meta)
    cache_dir = Path(args.out_cache)
    out_meta = Path(args.out_meta)

    ensure_dir(cache_dir)
    ensure_dir(out_meta.parent)

    df = pd.read_csv(meta_path)
    if "processed_audio_path" not in df.columns:
        raise ValueError("metadata_processed.csv must contain 'processed_audio_path' from Phase 1.")
    if "id" not in df.columns:
        raise ValueError("metadata_processed.csv must contain an 'id' column.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    print(f"[INFO] device={device}, compute_type={compute_type}, model={args.model}")

    # Load model ONCE (much faster than loading per file)
    asr = WhisperModel(args.model, device=device, compute_type=compute_type)

    json_paths = []
    ok = 0
    fail = 0

    for _, row in df.iterrows():
        sample_id = str(row["id"])
        audio_path = str(row["processed_audio_path"])

        if not audio_path or not os.path.exists(audio_path):
            print(f"[WARN] Missing audio for id={sample_id}: {audio_path}")
            json_paths.append("")
            fail += 1
            continue

        out_json = cache_dir / f"{sample_id}.json"

        # Resume support
        if out_json.exists():
            json_paths.append(str(out_json).replace("\\", "/"))
            ok += 1
            continue

        try:
            out = transcribe_with_word_timestamps(asr, audio_path, args.language)

            if not out["text"]:
                print(f"[WARN] Empty transcript for id={sample_id}")
            if len(out["words"]) == 0:
                print(f"[WARN] No word timestamps for id={sample_id}")

            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

            json_paths.append(str(out_json).replace("\\", "/"))
            ok += 1
            print(f"[OK] {sample_id} -> {out_json}")
        except Exception as e:
            print(f"[ERROR] Failed id={sample_id}: {e}")
            json_paths.append("")
            fail += 1

    df["json_path"] = json_paths
    df.to_csv(out_meta, index=False)

    print(f"\n[DONE] Wrote: {out_meta}")
    print(f"[SUMMARY] ok={ok}, failed={fail}")
    print("Next: Phase 3 (pause + duration extraction from word timestamps).")


if __name__ == "__main__":
    main()
