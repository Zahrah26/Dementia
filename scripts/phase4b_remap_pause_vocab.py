import argparse
from pathlib import Path
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/datasets/dataset_phase4.pt")
    ap.add_argument("--out", default="data/datasets/dataset_phase4_compact.pt")
    args = ap.parse_args()

    inp = Path(args.inp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    d = torch.load(inp, map_location="cpu")

    samples = d["samples"]
    # collect all unique ids
    uniq = set()
    for s in samples:
        uniq.update(s["pause_bin_ids"].tolist())

    uniq = sorted(uniq)
    id2new = {old: new for new, old in enumerate(uniq)}
    new_vocab_size = len(uniq)

    # remap in-place
    for s in samples:
        old = s["pause_bin_ids"]
        # vectorized remap
        mapped = torch.tensor([id2new[int(x)] for x in old.tolist()], dtype=old.dtype)
        s["pause_bin_ids"] = mapped

    d["samples"] = samples
    d["pause_vocab_size"] = new_vocab_size
    d["pause_id_mapping"] = {"min_old": int(min(uniq)), "max_old": int(max(uniq)), "new_vocab_size": int(new_vocab_size)}

    torch.save(d, out)

    print(f"[OK] Saved compact dataset: {out}")
    print(f"[INFO] old_max={max(uniq)}, old_unique={len(uniq)} -> new_vocab_size={new_vocab_size}")
    print(f"[INFO] pause ids are now in range: 0..{new_vocab_size-1}")


if __name__ == "__main__":
    main()
