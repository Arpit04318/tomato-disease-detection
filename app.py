import streamlit as st
import os, sys, time
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing import image as kimage
from utils import ensure_model, CLASS_NAMES, MODEL_DIR, download_and_prepare_dataset

st.set_page_config(page_title="Tomato Leaf Disease Detector", page_icon="🍅", layout="centered")

# Styling
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #fff 0%, #fff 100%); }
    .title { color: #b22222; font-weight: 700; }
    .big { font-size:28px; }
    </style>
    """, unsafe_allow_html=True
)

st.image("https://upload.wikimedia.org/wikipedia/commons/4/49/Tomato_leaf.jpg")  # decorative banner (external)

st.title("🍅 Tomato Leaf Disease Detector")
st.markdown("Upload a tomato leaf image and the model will predict its disease and show a short prevention tip.")

with st.sidebar:
    st.header("Info")
    st.write("Model: EfficientNetB0 (Tomato-only)")
    st.write("Developer: abcd")
    st.markdown("---")
    if st.button("Download & Prepare Model/Dataset"):
        with st.spinner("Preparing model & dataset (this may download files)…"):
            # ensure model and dataset exist
            ensure_model()
            st.success("Done — model available (or will be trained).")

uploaded_file = st.file_uploader("Choose a tomato leaf image...", type=["jpg","jpeg","png"])

# ensure model available (will download or train if missing)
model = ensure_model(load_model=True)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)
    st.markdown("**Predicting...**")
    with st.spinner("Running model..."):
        # preprocess
        img_resized = img.resize((224,224))
        x = np.array(img_resized)/255.0
        x = np.expand_dims(x, axis=0)
        preds = model.predict(x)
        idx = int(np.argmax(preds[0]))
        label = CLASS_NAMES[idx]
        confidence = float(preds[0][idx])
        # tips mapping
        TIPS = {
            "Tomato___Healthy": "Plant looks healthy. Continue good watering and crop rotation.",
            "Tomato___Early_blight": "Early blight: Remove affected leaves, apply copper fungicide, rotate crops.",
            "Tomato___Late_blight": "Late blight: Remove infected plants, use approved fungicides, avoid overhead irrigation.",
            "Tomato___Bacterial_spot": "Bacterial spot: Remove infected leaves, avoid working when wet, use certified seeds.",
            "Tomato___Leaf_Mould": "Leaf mold: Improve air circulation; apply fungicide if needed.",
            "Tomato___Septoria_leaf_spot": "Septoria leaf spot: Remove infected leaves, improve spacing and sanitation.",
            "Tomato___Spider_mites": "Spider mites: Use miticides or introduce predators; avoid plant stress.",
            "Tomato___Target_Spot": "Target spot: Remove infected debris; fungicide for severe cases.",
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "TYLCV: Control whiteflies, remove infected plants; use resistant varieties.",
            "Tomato___Tomato_mosaic_virus": "Mosaic virus: Remove infected plants; sterilize tools and avoid tobacco contact."
        }
        tip = TIPS.get(label, "No tip available for this class.")
        # show result
        st.markdown(f"### Result: **{label.replace('_', ' ')}**")
        st.progress(int(confidence*100))
        st.write(f"Confidence: **{confidence*100:.2f}%**")
        st.info(f"Prevention tip: {tip}")
        st.success("Prediction complete!")


st.markdown('---')
st.caption("Model trained on the Tomato subset of PlantVillage dataset. For local demos you can run the included training script to improve accuracy.")
