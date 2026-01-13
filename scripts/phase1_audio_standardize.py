import os
import subprocess
import pandas as pd
from pathlib import Path

META_CSV = Path("data/metadata/metadata.csv")
OUT_DIR = Path("data/processed_audio")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000  # 16 kHz
TARGET_CHANNELS = 1  # mono

def ffmpeg_exists() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except Exception:
        return False

def convert_audio(in_path: str, out_path: str) -> None:
    """
    Convert audio to mono 16k wav using ffmpeg.
    """
    cmd = [
        "ffmpeg",
        "-y",                      # overwrite
        "-i", in_path,
        "-ac", str(TARGET_CHANNELS),
        "-ar", str(TARGET_SR),
        "-vn",
        out_path
    ]
    subprocess.run(cmd, capture_output=True, check=True)

def main():
    if not ffmpeg_exists():
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg first.\n"
            "Windows: https://www.gyan.dev/ffmpeg/builds/\n"
            "Mac: brew install ffmpeg\n"
            "Linux: sudo apt-get install ffmpeg"
        )

    df = pd.read_csv(META_CSV)

    processed_paths = []
    for _, row in df.iterrows():
        sample_id = str(row["id"])
        in_path = str(row["audio_path"])
        out_path = OUT_DIR / f"{sample_id}.wav"

        try:
            convert_audio(in_path, str(out_path))
            processed_paths.append(str(out_path).replace("\\", "/"))
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Failed: {in_path}")
            print(e.stderr.decode("utf-8", errors="ignore"))
            processed_paths.append("")

    df["processed_audio_path"] = processed_paths
    out_csv = Path("data/metadata/metadata_processed.csv")
    df.to_csv(out_csv, index=False)
    print(f"[OK] Wrote: {out_csv}")
    print("Next: Use processed_audio_path for WhisperX in Phase 2.")

if __name__ == "__main__":
    main()
