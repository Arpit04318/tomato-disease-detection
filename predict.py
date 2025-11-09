import sys, os
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image as kimage
from utils import ensure_model, MODEL_FILE, CLASS_NAMES

def predict(img_path):
    model = ensure_model(load_model=True)
    img = Image.open(img_path).convert("RGB").resize((224,224))
    x = np.array(img)/255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)
    idx = int(preds.argmax(axis=1)[0])
    print(f"Prediction: {CLASS_NAMES[idx]} ({preds[0][idx]*100:.2f}% confidence)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
    else:
        predict(sys.argv[1])
