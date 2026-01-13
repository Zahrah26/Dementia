import os
import json
import argparse
from pathlib import Path

import pandas as pd
import torch

# WhisperX imports
import whisperx

import silero_vad

# --- PyTorch >=2.6 safety allowlist for silero checkpoints (used by WhisperX VAD) ---
import torch
from omegaconf.listconfig import ListConfig
from omegaconf.dictconfig import DictConfig

# Allow these OmegaConf classes to be loaded when weights_only=True
torch.serialization.add_safe_globals([ListConfig, DictConfig])



def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def safe_words_from_alignment(aligned_segments):
    """
    WhisperX alignment output contains segments with word-level timestamps.
    We flatten them to a simple list: [{"word": ..., "start": ..., "end": ...}, ...]
    """
    words = []
    if not aligned_segments:
        return words

    for seg in aligned_segments:
        seg_words = seg.get("words", [])
        for w in seg_words:
            # Some words may have missing timestamps; skip them safely
            if w is None:
                continue
            word = str(w.get("word", "")).strip()
            start = w.get("start", None)
            end = w.get("end", None)
            if not word:
                continue
            if start is None or end is None:
                continue
            words.append({"word": word, "start": float(start), "end": float(end)})
    return words


def run_whisperx_on_file(
    audio_path: str,
    model_name: str,
    device: str,
    compute_type: str,
    language: str | None = None
) -> dict:
    """
    Returns dict with:
      - "text": transcript text
      - "words": list of word timestamps
    """
    # 1) Load ASR model
    asr_model = whisperx.load_model(model_name, device=device, compute_type=compute_type)

    # 2) Transcribe
    audio = whisperx.load_audio(audio_path)
    result = asr_model.transcribe(audio, language=language)

    # 3) Align to get word timestamps
    # WhisperX needs an alignment model for the detected language
    detected_lang = result.get("language", language or "en")
    align_model, metadata = whisperx.load_align_model(language_code=detected_lang, device=device)

    aligned = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        device
    )

    words = safe_words_from_alignment(aligned.get("segments", []))

    return {
        "language": detected_lang,
        "text": (result.get("text") or "").strip(),
        "words": words
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="data/metadata/metadata_processed.csv", help="Input metadata CSV (from Phase 1)")
    parser.add_argument("--out_cache", default="data/cache", help="Cache folder for JSON outputs")
    parser.add_argument("--out_meta", default="data/metadata/metadata_asr.csv", help="Output metadata CSV with json_path")
    parser.add_argument("--model", default="base", help="Whisper model size: tiny/base/small/medium/large-v2 etc.")
    parser.add_argument("--language", default=None, help="Force language code (e.g., en). Leave None to auto-detect.")
    args = parser.parse_args()

    meta_path = Path(args.meta)
    cache_dir = Path(args.out_cache)
    out_meta = Path(args.out_meta)

    ensure_dir(cache_dir)
    ensure_dir(out_meta.parent)

    df = pd.read_csv(meta_path)

    if "processed_audio_path" not in df.columns:
        raise ValueError("metadata_processed.csv must contain 'processed_audio_path' from Phase 1.")

    # Choose device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Compute type:
    # - On GPU: float16 is faster
    # - On CPU: int8 is more memory-friendly
    if device == "cuda":
        compute_type = "float16"
    else:
        compute_type = "int8"

    print(f"[INFO] device={device}, compute_type={compute_type}, model={args.model}")

    json_paths = []
    ok = 0
    fail = 0

    for i, row in df.iterrows():
        sample_id = str(row["id"])
        audio_path = str(row["processed_audio_path"])

        if not audio_path or not os.path.exists(audio_path):
            print(f"[WARN] Missing audio for id={sample_id}: {audio_path}")
            json_paths.append("")
            fail += 1
            continue

        out_json = cache_dir / f"{sample_id}.json"

        # Skip if already exists (useful for restarting)
        if out_json.exists():
            json_paths.append(str(out_json).replace("\\", "/"))
            ok += 1
            continue

        try:
            out = run_whisperx_on_file(
                audio_path=audio_path,
                model_name=args.model,
                device=device,
                compute_type=compute_type,
                language=args.language
            )

            # Basic sanity checks
            if not out["text"]:
                print(f"[WARN] Empty transcript for id={sample_id}")
            if len(out["words"]) == 0:
                print(f"[WARN] No word timestamps for id={sample_id} (alignment may have failed)")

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
    print("Next: Phase 3 (pause + duration extraction from json words) and Phase 7 training.")


if __name__ == "__main__":
    main()
