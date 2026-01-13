import json
import argparse
from pathlib import Path

MAX_SECONDS = 3.0
BIN_MS = 10  # 10ms bins -> 300 bins for 3 seconds


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def quantize(seconds: float, max_seconds: float = MAX_SECONDS, bin_ms: int = BIN_MS) -> int:
    seconds = clamp(seconds, 0.0, max_seconds)
    bin_size = bin_ms / 1000.0
    return int(seconds / bin_size)  # 0..(max_seconds/bin_size)


def extract_pause_features(cache_json: Path) -> dict:
    js = json.loads(cache_json.read_text(encoding="utf-8"))
    words = js.get("words", [])
    text = js.get("text", "")

    # sort just in case
    words = sorted(words, key=lambda w: float(w.get("start", 0.0)))

    feats = []
    for i, w in enumerate(words):
        start = float(w.get("start", 0.0))
        end = float(w.get("end", start))
        word = str(w.get("word", "")).strip()

        word_dur = max(0.0, end - start)

        if i < len(words) - 1:
            next_start = float(words[i + 1].get("start", end))
            pause = max(0.0, next_start - end)
        else:
            pause = 0.0

        feats.append({
            "word": word,
            "start": start,
            "end": end,
            "word_duration": word_dur,
            "pause_after": pause,
            "word_dur_bin": quantize(word_dur),
            "pause_bin": quantize(pause),
        })

    return {
        "text": text,
        "num_words": len(words),
        "max_seconds": MAX_SECONDS,
        "bin_ms": BIN_MS,
        "features": feats
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", default="data/cache", help="Folder containing <id>.json from Phase 2")
    parser.add_argument("--out_dir", default="data/features", help="Folder to write pause feature JSONs")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    files = sorted(cache_dir.glob("*.json"))
    if not files:
        raise RuntimeError(f"No cache JSONs found in {cache_dir}")

    ok = 0
    for f in files:
        out_path = out_dir / f"{f.stem}_pause.json"
        feats = extract_pause_features(f)
        out_path.write_text(json.dumps(feats, ensure_ascii=False, indent=2), encoding="utf-8")
        ok += 1

    print(f"[OK] Wrote {ok} pause feature files to {out_dir}")
    print("Next: Phase 4 (tokenization + mapping pause bins to tokens)")

if __name__ == "__main__":
    main()
