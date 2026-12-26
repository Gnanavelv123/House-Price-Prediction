@st.cache_resource
def load_model():
    st.write("### Deployment Diagnostics")

    st.write("Current directory:", str(BASE_DIR))
    st.write("Model path:", str(MODEL_PATH))
    st.write("Model exists:", MODEL_PATH.exists())
    st.write("Metadata exists:", METADATA_PATH.exists())

    models_folder = BASE_DIR / "models"

    if models_folder.exists():
        st.write("Model folder contents:", [
            file.name for file in models_folder.iterdir()
        ])
    else:
        st.error("Models folder does not exist!")

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata