from pathlib import Path
import tempfile

import streamlit as st
import torch

from src.violence_detection.inference import load_checkpoint, predict_video


st.set_page_config(page_title="Violence Detection", page_icon="VD", layout="centered")
st.title("Violence Detection")

checkpoint_path = st.text_input("Checkpoint", "checkpoints/best_c3d.pt")
clips = st.slider("Clips", min_value=1, max_value=10, value=5)
uploaded_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        video_path = Path(tmp.name)

    st.video(str(video_path))

    if st.button("Predict", type="primary"):
        if not Path(checkpoint_path).exists():
            st.error(f"Checkpoint not found: {checkpoint_path}")
        else:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            model, config = load_checkpoint(checkpoint_path, device=device)
            result = predict_video(model, video_path, config=config, device=device, clips=clips)

            st.metric("Prediction", result["label"])
            st.progress(result["violence_probability"])
            st.write(
                {
                    "violence_probability": round(result["violence_probability"], 4),
                    "non_violence_probability": round(result["non_violence_probability"], 4),
                    "device": device,
                }
            )
