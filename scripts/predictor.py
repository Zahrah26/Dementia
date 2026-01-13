import json
from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from faster_whisper import WhisperModel

from scripts.phase6_model_and_loader import PauseAwareTransformer

# Match Phase 3 settings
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


def build_word_level_combined_bins(words: List[Dict[str, Any]]) -> List[int]:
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

        wd_bin = max(0, min(NUM_BINS - 1, quantize(wd)))
        p_bin = max(0, min(NUM_BINS - 1, quantize(pause)))
        combined.append(combine_bins(wd_bin, p_bin, NUM_BINS))

    return combined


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


def build_pause_mapping_from_dataset(dataset_pt: str) -> Dict[int, int]:
    ds = torch.load(dataset_pt, map_location="cpu")
    uniq = set()
    for s in ds["samples"]:
        uniq.update(s["pause_bin_ids"].tolist())
    uniq = sorted(uniq)
    return {old: new for new, old in enumerate(uniq)}


def remap_pause_ids(old_ids: torch.Tensor, mapping: Dict[int, int]) -> torch.Tensor:
    old_list = old_ids.tolist()
    new_list = [mapping.get(int(x), 0) for x in old_list]
    return torch.tensor(new_list, dtype=old_ids.dtype)


class Predictor:
    """
    Loads everything once:
      - whisper model
      - tokenizer
      - pause mapping
      - pause-aware classifier checkpoint
    Then predicts quickly for each uploaded audio.
    """
    def __init__(
        self,
        ckpt_path: str,
        dataset_pt: str = "data/datasets/dataset_phase4_compact.pt",
        base_model: str = "bert-base-uncased",
        whisper_model: str = "base",
        max_length: int = 256,
        language: Optional[str] = None
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if self.device == "cuda" else "int8"

        self.whisper = WhisperModel(whisper_model, device=self.device, compute_type=compute_type)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)

        ds = torch.load(dataset_pt, map_location="cpu")
        self.pause_vocab_size = int(ds["pause_vocab_size"])
        self.pause_mapping = build_pause_mapping_from_dataset(dataset_pt)

        ckpt = torch.load(ckpt_path, map_location="cpu")
        self.model = PauseAwareTransformer(base_model, self.pause_vocab_size).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.max_length = max_length
        self.language = language
        self.base_model = base_model
        self.ckpt_path = ckpt_path
        self.dataset_pt = dataset_pt
        self.whisper_model = whisper_model

    def predict(self, audio_path: str) -> Dict[str, Any]:
        asr_out = transcribe_with_word_timestamps(self.whisper, audio_path, self.language)
        text = asr_out["text"]
        words_ts = asr_out["words"]

        if not text:
            raise RuntimeError("Empty transcript. Try a larger whisper model or check audio quality.")
        if len(words_ts) == 0:
            raise RuntimeError("No word timestamps found. Try a larger whisper model or ensure audio is clear.")

        combined_bins = build_word_level_combined_bins(words_ts)

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        word_list = [w["word"].strip() for w in words_ts if w.get("word")]
        token_to_word = map_tokens_to_word_indices(self.tokenizer, word_list, self.max_length)

        pause_ids = torch.zeros(self.max_length, dtype=torch.long)
        for t_pos, w_i in enumerate(token_to_word):
            if w_i is None or w_i < 0 or w_i >= len(combined_bins):
                pause_ids[t_pos] = 0
            else:
                pause_ids[t_pos] = combined_bins[w_i]

        pause_ids = remap_pause_ids(pause_ids, self.pause_mapping).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask, pause_ids)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy().tolist()

        pred = int(torch.argmax(logits, dim=1).item())
        return {
            "audio": str(Path(audio_path)).replace("\\", "/"),
            "asr_language": asr_out.get("language"),
            "transcript": text,
            "transcript_preview": text[:600],
            "prob_HC_0": float(probs[0]),
            "prob_AD_1": float(probs[1]),
            "pred_label": pred,
            "pred_label_name": "AD(1)" if pred == 1 else "HC(0)",
            "ckpt": self.ckpt_path,
            "base_model": self.base_model,
            "whisper_model": self.whisper_model
        }
