import os, shutil, zipfile, requests, sys, time
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing import image_dataset_from_directory
import numpy as np

MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "final_model.h5")
CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mould",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Healthy"
]

PLANTVILLAGE_ZIP_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/PlantVillage.zip"
DATA_DIR = "data_plantvillage"

def download_and_prepare_dataset():
    # Download the PlantVillage zip (if not already present)
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = tf.keras.utils.get_file("PlantVillage.zip", origin=PLANTVILLAGE_ZIP_URL, extract=False)
    # extract into DATA_DIR
    import zipfile
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    return DATA_DIR

def filter_tomato_classes(extracted_dir="data_plantvillage/PlantVillage"):
    # PlantVillage unzips to a folder containing class folders; filter tomato classes into 'tomato_data' dir
    src = os.path.join(extracted_dir)
    dst = "tomato_data"
    if os.path.exists(dst):
        return dst
    os.makedirs(dst, exist_ok=True)
    for cls in os.listdir(src):
        if cls.startswith("Tomato__") or cls.startswith("Tomato___") or "Tomato" in cls:
            # copy
            src_cls = os.path.join(src, cls)
            if os.path.isdir(src_cls):
                dst_cls = os.path.join(dst, cls.replace(" ", "_"))
                shutil.copytree(src_cls, dst_cls)
    return dst

def build_and_train_small_model(tomato_dir="tomato_data", epochs=3):
    # quick train: create image datasets, small training for demo purposes
    img_size = (224,224)
    batch = 32
    train_ds = image_dataset_from_directory(tomato_dir, validation_split=0.2, subset="training",
                                            seed=123, image_size=img_size, batch_size=batch, label_mode="categorical")
    val_ds = image_dataset_from_directory(tomato_dir, validation_split=0.2, subset="validation",
                                          seed=123, image_size=img_size, batch_size=batch, label_mode="categorical")
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=img_size+(3,))
    base.trainable = False
    inputs = layers.Input(shape=img_size+(3,))
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(train_ds.element_spec[1].shape[-1], activation="softmax")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_FILE)
    return model

def ensure_model(load_model=True):
    # If model exists on disk, load it; otherwise attempt to download pretrained from a remote URL (placeholder),
    # if that fails, download PlantVillage and train a small demo model automatically.
    if os.path.exists(MODEL_FILE):
        if load_model:
            return tf.keras.models.load_model(MODEL_FILE)
        return True
    # Try to download a hosted model (NOT available) -- placeholder flow
    # For now, fallback to training quickly (may take time)
    try:
        # Attempt to download sample pretrained model from a URL (this is a placeholder and may 404)
        remote = "https://example.com/pretrained_tomato_model/final_model.h5"
        # this will likely fail, so we move to training fallback
    except Exception as e:
        pass
    # Fallback: download PlantVillage and train a small model for demo
    print("Model not found locally. Downloading PlantVillage dataset and training a demo model (this may take some time).")
    data_dir = download_and_prepare_dataset()
    tomato_dir = filter_tomato_classes(os.path.join(data_dir, "PlantVillage"))
    model = build_and_train_small_model(tomato_dir, epochs=3)
    if load_model:
        return model
    return True
