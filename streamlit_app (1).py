import base64
import io
import os
import re
import tempfile
import time
import urllib.request

import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Link file model di GitHub Releases
MODEL_URL = "https://github.com/putuulanc/Website/releases/download/v1/best.pt"
MODEL_PATH = "best.pt"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Klasifikasi MRI Lumbar Spine", layout="wide")
st.markdown("""<style>
.stApp {background:#0b1220}
[data-testid="stHeader"] {display:none}
.block-container, [data-testid="stMainBlockContainer"] {padding:0; max-width:100%}
</style>""", unsafe_allow_html=True)

# Penghubung: permintaan /predict dari index.html diteruskan ke Python
BRIDGE = """<script>
const post = (type, d) => parent.postMessage({isStreamlitMessage: true, type, ...d}, "*");
let pending = null;
window.fetch = (url, opt) => new Promise(resolve => {
  const f = opt.body.get("image"), r = new FileReader();
  r.onload = () => {
    pending = {id: Date.now() + "-" + Math.random(), resolve};
    post("streamlit:setComponentValue", {dataType: "json",
      value: {id: pending.id, name: f.name, data: r.result.split(",")[1]}});
  };
  r.readAsDataURL(f);
});
addEventListener("message", e => {
  if (e.data.type !== "streamlit:render") return;
  const res = e.data.args.result;
  if (pending && res && res.id === pending.id) {
    pending.resolve({ok: !res.body.error, json: async () => res.body});
    pending = null;
  }
});
addEventListener("DOMContentLoaded", () => {
  post("streamlit:componentReady", {apiVersion: 1});
  const w = document.querySelector(".wrap");
  new ResizeObserver(() => post("streamlit:setFrameHeight", {height: w.offsetHeight})).observe(w);
});
</script>
</head>"""


@st.cache_resource
def build_page():
    with open(os.path.join(BASE_DIR, "index.html"), encoding="utf-8") as f:
        html = f.read()
    html = re.sub(r"{% if demo %}.*?{% endif %}", "", html, flags=re.S)
    html = html.replace("Tanggal: ${data.meta.waktu}", "Waktu proses: ${data.meta.waktu}")
    html = html.replace("</head>", BRIDGE, 1)
    folder = tempfile.mkdtemp()
    with open(os.path.join(folder, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    return folder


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


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def predict(request):
    try:
        start = time.time()
        image = Image.open(io.BytesIO(base64.b64decode(request["data"]))).convert("RGB")
        with torch.no_grad():
            probs = torch.softmax(model(transform(image).unsqueeze(0)), dim=1)[0]
        results = [{"label": c, "prob": round(p * 100, 2)} for c, p in zip(classes, probs.tolist())]
        results.sort(key=lambda x: x["prob"], reverse=True)
        return {"results": results, "meta": {
            "file": request["name"],
            "ukuran": f"{image.width} x {image.height}",
            "waktu": f"{(time.time() - start) * 1000:.2f} ms",
        }}
    except Exception as e:
        return {"error": str(e)}


model, classes = load_model()
page = components.declare_component("halaman_mri", path=build_page())
request = page(result=st.session_state.get("result"), key="mri", default=None)

if request and request["id"] != st.session_state.get("done"):
    st.session_state["result"] = {"id": request["id"], "body": predict(request)}
    st.session_state["done"] = request["id"]
    st.rerun()
