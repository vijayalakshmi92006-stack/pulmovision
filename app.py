import os
import urllib.request

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.densenet import preprocess_input

MODEL_URL = "https://github.com/vijayalakshmi92006-stack/pulmovision/releases/download/v1/pulmo.keras"
NAMES = ["Normal", "Pneumonia", "COVID-19", "TB"]

st.set_page_config(page_title="PulmoVision AI")
st.title("PulmoVision AI")
st.caption("Student screening-support prototype. Not a medical diagnosis.")


@st.cache_resource
def load_model():
    if not os.path.exists("pulmo.keras"):
        urllib.request.urlretrieve(MODEL_URL, "download.keras")
        os.replace("download.keras", "pulmo.keras")
    return tf.keras.models.load_model("pulmo.keras")


def predict_with_heatmap(image):
    model = load_model()
    x = tf.image.resize(np.array(image), (224, 224))
    x = preprocess_input(x)[None]
    cam_model = tf.keras.Model(
        model.inputs, [model.get_layer("relu").output, model.output])
    with tf.GradientTape() as tape:
        features, probs = cam_model(x)
        probs = probs[0] if isinstance(probs, list) else probs
        top = int(tf.argmax(probs[0]))
        score = probs[:, top]
    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(features[0] * weights[0], axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = Image.fromarray(np.uint8(255 * cam.numpy())).resize(image.size)
    red = Image.new("RGB", image.size, (255, 0, 0))
    mask = cam.point(lambda v: int(v * 0.5))
    return probs[0].numpy(), Image.composite(red, image, mask)


report = ["PulmoVision AI report (prototype, not a diagnosis)"]

st.header("1. Chest X-ray")
upload = st.file_uploader("Upload a chest X-ray", type=["png", "jpg", "jpeg"])
if upload:
    image = Image.open(upload).convert("RGB")
    probs, heatmap = predict_with_heatmap(image)
    best = int(np.argmax(probs))
    st.subheader(f"Result: {NAMES[best]} ({probs[best]:.0%})")
    left, right = st.columns(2)
    left.image(image, caption="X-ray")
    right.image(heatmap, caption="Grad-CAM: areas that influenced the result")
    for name, p in zip(NAMES, probs):
        st.write(f"{name}: {p:.1%}")
        report.append(f"{name}: {p:.1%}")

st.header("2. Spirometry")
fev1 = st.number_input("FEV1 (litres)", 0.0, 10.0, 0.0, 0.1)
fvc = st.number_input("FVC (litres)", 0.0, 10.0, 0.0, 0.1)
if fev1 > 0 and fvc > 0:
    if fev1 > fvc:
        st.error("FEV1 cannot be more than FVC. Check the values.")
    else:
        ratio = fev1 / fvc
        if ratio < 0.70:
            note = "Possible airflow obstruction. A doctor must confirm."
        else:
            note = "Ratio does not suggest obstruction. This does not rule out disease."
        st.subheader(f"FEV1/FVC = {ratio:.2f}")
        st.write(note)
        report.append(f"FEV1/FVC: {ratio:.2f}. {note}")

if len(report) > 1:
    st.download_button("Download report", "\n".join(report), "report.txt")
