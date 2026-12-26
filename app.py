from pathlib import Path
import json
import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

# Deployment diagnostics
st.write("### Deployment Diagnostics")
st.write("Current directory:", BASE_DIR)
st.write("Model path:", MODEL_PATH)
st.write("Model exists:", MODEL_PATH.is_file())
st.write("Metadata exists:", METADATA_PATH.is_file())

models_folder = BASE_DIR / "models"

if models_folder.exists():
    st.write("Models folder contents:", [
        file.name for file in models_folder.iterdir()
    ])
else:
    st.error("Models folder does not exist!")


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        return None, None

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()

if model is None:
    st.error("Trained model not found. Please check deployment files.")
    st.stop()

st.success("Model loaded successfully!")
st.write("Model metadata:", metadata)