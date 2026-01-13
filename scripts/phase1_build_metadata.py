import os
import csv
import re
from pathlib import Path

RAW_AUDIO_DIR = Path("data/raw_audio")
OUT_CSV = Path("data/metadata/metadata.csv")

# Supported audio extensions
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

# Label mapping
LABELS = {
    "HC": 0,
    "AD": 1,
}

def infer_speaker_id(filename: str) -> str:
    """
    Try to infer a speaker_id from the filename.
    You can edit this rule to match your dataset naming.
    Examples:
      - "S001_cookie.wav" -> "S001"
      - "speaker12_task1.mp3" -> "speaker12"

    If nothing matches, we return the full stem (filename without extension),
    but it's better to have a stable speaker id.
    """
    stem = Path(filename).stem

    # Common pattern: starting token like S001 / S12 / speaker12
    m = re.match(r"^(S\d+|speaker\d+)", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1)

    # Another pattern: tokens separated by underscore, take first token
    if "_" in stem:
        return stem.split("_")[0]

    return stem


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for class_name, label in LABELS.items():
        class_dir = RAW_AUDIO_DIR / class_name
        if not class_dir.exists():
            print(f"[WARN] Missing folder: {class_dir}")
            continue

        for root, _, files in os.walk(class_dir):
            for f in files:
                ext = Path(f).suffix.lower()
                if ext not in AUDIO_EXTS:
                    continue

                audio_path = Path(root) / f
                sample_id = audio_path.stem
                speaker_id = infer_speaker_id(f)

                rows.append({
                    "id": sample_id,
                    "audio_path": str(audio_path).replace("\\", "/"),
                    "label": label,
                    "speaker_id": speaker_id
                })

    if not rows:
        raise RuntimeError(
            "No audio files found. Check data/raw_audio/HC and data/raw_audio/AD."
        )

    # Write CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["id", "audio_path", "label", "speaker_id"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
