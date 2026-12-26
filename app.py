
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏡",
    layout="wide"
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()

st.title("🏡 House Price Prediction System")
st.write(
    "Enter the property details below to estimate its house price "
    "using a Machine Learning model."
)

if model is None:
    st.error(
        "Trained model not found. Please run "
        "`python train_model.py` first."
    )
    st.stop()

medians = metadata["medians"]
minimums = metadata["minimums"]
maximums = metadata["maximums"]

st.info("Dataset: King County, USA | Currency: US Dollars (USD)")

st.subheader("Enter Property Details")

def number_field(label, feature, integer=False):
    minimum = float(minimums[feature])
    maximum = float(maximums[feature])
    default = float(medians[feature])

    if maximum <= minimum:
        maximum = minimum + 1

    default = max(minimum, min(default, maximum))

    if integer:
        return st.number_input(
            label,
            min_value=int(minimum),
            max_value=int(maximum),
            value=int(round(default)),
            step=1
        )

    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=default,
        step=0.5,
        format="%.2f"
    )


with st.form("house_prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        bedrooms = number_field("Bedrooms", "bedrooms", True)
        bathrooms = number_field("Bathrooms", "bathrooms")
        sqft_living = number_field("Living Area (sq ft)", "sqft_living", True)
        sqft_lot = number_field("Lot Area (sq ft)", "sqft_lot", True)
        floors = number_field("Number of Floors", "floors")

    with col2:
        waterfront = number_field("Waterfront (0 or 1)", "waterfront", True)
        view = number_field("View Rating", "view", True)
        condition = number_field("House Condition (1-5)", "condition", True)
        grade = number_field("Construction Grade", "grade", True)
        yr_built = number_field("Year Built", "yr_built", True)

    with col3:
        yr_renovated = number_field("Year Renovated (0 if never)", "yr_renovated", True)
        lat = number_field("Latitude", "lat")
        long = number_field("Longitude", "long")
        sqft_living15 = number_field("Nearby Houses Living Area", "sqft_living15", True)
        sqft_lot15 = number_field("Nearby Houses Lot Area", "sqft_lot15", True)

    submitted = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )


if submitted:
    input_data = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "grade": grade,
        "yr_built": yr_built,
        "yr_renovated": yr_renovated,
        "lat": lat,
        "long": long,
        "sqft_living15": sqft_living15,
        "sqft_lot15": sqft_lot15
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        label="Estimated House Price",
        value=f"${prediction:,.2f}"
    )

    st.caption(
        "This is a machine learning estimate, not an official "
        "property valuation or guaranteed market price."
    )

with st.expander("View Model Evaluation Results"):
    metrics = metadata["metrics"]

    st.write(f"**MAE:** ${metrics['MAE']:,.2f}")
    st.write(f"**RMSE:** ${metrics['RMSE']:,.2f}")
    st.write(f"**R² Score:** {metrics['R2_Score']:.4f}")

    st.write(
        "The evaluation metrics are calculated using the held-out "
        "test dataset."
    )

st.divider()
st.caption("House Price Prediction System | Built with Python and Streamlit")
