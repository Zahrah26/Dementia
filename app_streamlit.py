import json
import tempfile
from pathlib import Path

import streamlit as st

from scripts.predictor import Predictor

st.set_page_config(page_title="Dementia Speech Screening Demo", layout="centered")

st.title("🧠 Dementia Speech Screening (Demo)")
st.caption("Upload an audio file → transcript + pause-aware transformer → prediction (HC vs AD).")

# Sidebar controls
st.sidebar.header("Model settings")

ckpt_path = st.sidebar.text_input("Checkpoint", value="outputs/fold4/best.pt")
dataset_pt = st.sidebar.text_input("Dataset PT", value="data/datasets/dataset_phase4_compact.pt")
base_model = st.sidebar.selectbox("Transformer", ["bert-base-uncased"], index=0)
whisper_model = st.sidebar.selectbox("Whisper model", ["tiny", "base", "small", "medium", "large-v3"], index=1)
max_length = st.sidebar.slider("Max token length", 128, 512, 256, step=64)
language = st.sidebar.text_input("Language (optional)", value="")  # e.g. en

st.sidebar.markdown("---")
st.sidebar.write("Tip: start with `fold4/best.pt` and `whisper_model=base`.")

uploaded = st.file_uploader("Upload audio (.wav, .mp3, .m4a)", type=["wav", "mp3", "m4a", "flac", "ogg"])

@st.cache_resource
def load_predictor(ckpt, dspt, base, wmodel, maxlen, lang):
    lang = lang.strip() if lang else None
    return Predictor(
        ckpt_path=ckpt,
        dataset_pt=dspt,
        base_model=base,
        whisper_model=wmodel,
        max_length=maxlen,
        language=lang
    )

if uploaded is None:
    st.info("Upload an audio file to test the model.")
    st.stop()

# Save uploaded file to a temp location
with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}") as tmp:
    tmp.write(uploaded.read())
    tmp_path = tmp.name

st.write("File received:", uploaded.name)

# Load predictor once
try:
    predictor = load_predictor(ckpt_path, dataset_pt, base_model, whisper_model, max_length, language)
except Exception as e:
    st.error(f"Failed to load model or resources: {e}")
    st.stop()

# Predict
with st.spinner("Running ASR + extracting pauses + predicting..."):
    try:
        out = predictor.predict(tmp_path)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()
    finally:
        # clean temp file
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

st.subheader("Prediction")
st.write(f"**Predicted class:** {out['pred_label_name']}")
st.write(f"**Probability AD(1):** {out['prob_AD_1']:.4f}")
st.write(f"**Probability HC(0):** {out['prob_HC_0']:.4f}")

st.subheader("Transcript preview")
st.text_area("ASR output", out["transcript_preview"], height=200)

with st.expander("Full output (JSON)"):
    st.code(json.dumps(out, indent=2), language="json")

# Optional logging
Path("outputs").mkdir(exist_ok=True)
log_path = Path("outputs") / "streamlit_predictions.jsonl"
with open(log_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(out) + "\n")

st.caption(f"Logged to: {log_path}")
