import os
import urllib.request

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Link file model di GitHub Releases
MODEL_URL = "https://github.com/putuulanc/Website/releases/download/v1/best.pt"
MODEL_PATH = "best.pt"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".tmp")
        os.replace(MODEL_PATH + ".tmp", MODEL_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes


st.title("Klasifikasi Citra MRI Herniasi Diskus")
st.caption("Hanya untuk penelitian, bukan diagnosis medis. Jangan unggah citra pasien asli.")

model, classes = load_model()
file = st.file_uploader("Unggah citra MRI", type=["jpg", "jpeg", "png", "bmp"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)

    with torch.no_grad():
        probs = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0]

    results = sorted(zip(classes, probs.tolist()), key=lambda x: x[1], reverse=True)
    st.success(f"Prediksi: {results[0][0]} ({results[0][1] * 100:.2f}%)")

    for label, p in results:
        st.progress(p, text=f"{label}: {p * 100:.2f}%")
