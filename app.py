
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        return None, None

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    return model, metadata


model, metadata = load_model()


# --------------------------------------------------
# CHECK MODEL
# --------------------------------------------------

if model is None:
    st.error(
        "Trained model not found. "
        "Please check the models folder."
    )
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🏠 House Price Prediction System")

st.markdown(
    """
    ### Predict House Prices Using Machine Learning

    Enter the property details below to estimate its
    market value using a trained Linear Regression model.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("About This Project")

st.sidebar.info(
    """
    **House Price Prediction**

    Machine Learning Model:
    Linear Regression

    Dataset:
    King County House Sales Dataset

    Technology:
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit
    """
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Developed as a Machine Learning project."
)


# --------------------------------------------------
# INPUT HELPERS
# --------------------------------------------------

medians = metadata["medians"]
minimums = metadata["minimums"]
maximums = metadata["maximums"]


def number_input(label, feature, step=1.0):

    minimum = float(minimums[feature])
    maximum = float(maximums[feature])
    default = float(medians[feature])

    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=default,
        step=step,
        key=feature
    )


# --------------------------------------------------
# HOUSE DETAILS FORM
# --------------------------------------------------

st.subheader("📋 Enter Property Details")

with st.form("house_prediction_form"):

    st.markdown("#### 🏡 Basic Property Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        bedrooms = number_input(
            "Bedrooms",
            "bedrooms"
        )

    with col2:
        bathrooms = number_input(
            "Bathrooms",
            "bathrooms",
            0.25
        )

    with col3:
        floors = number_input(
            "Number of Floors",
            "floors",
            0.5
        )

    st.markdown("#### 📐 Property Area")

    col1, col2 = st.columns(2)

    with col1:
        sqft_living = number_input(
            "Living Area (sqft)",
            "sqft_living"
        )

        sqft_lot = number_input(
            "Lot Area (sqft)",
            "sqft_lot"
        )

        sqft_living15 = number_input(
            "Nearby Houses Living Area (sqft)",
            "sqft_living15"
        )

    with col2:
        sqft_lot15 = number_input(
            "Nearby Houses Lot Area (sqft)",
            "sqft_lot15"
        )

        grade = number_input(
            "Construction Grade (1-13)",
            "grade"
        )

        condition = number_input(
            "House Condition (1-5)",
            "condition"
        )

    st.markdown("#### 🌍 Location Information")

    col1, col2 = st.columns(2)

    with col1:
        latitude = number_input(
            "Latitude",
            "lat",
            0.0001
        )

    with col2:
        longitude = number_input(
            "Longitude",
            "long",
            0.0001
        )

    st.markdown("#### 🏗️ Additional Information")

    col1, col2 = st.columns(2)

    with col1:
        yr_built = number_input(
            "Year Built",
            "yr_built"
        )

        yr_renovated = number_input(
            "Year Renovated (0 if never)",
            "yr_renovated"
        )

    with col2:
        waterfront = st.selectbox(
            "Waterfront Property",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        view = number_input(
            "View Rating (0-4)",
            "view"
        )

    st.markdown("---")

    predict_button = st.form_submit_button(
        "🔍 Predict House Price",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    input_data = pd.DataFrame(
        [[
            bedrooms,
            bathrooms,
            sqft_living,
            sqft_lot,
            floors,
            waterfront,
            view,
            condition,
            grade,
            yr_built,
            yr_renovated,
            latitude,
            longitude,
            sqft_living15,
            sqft_lot15
        ]],
        columns=metadata["features"]
    )

    try:

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("📊 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Estimated House Price",
                value=f"${prediction:,.2f}"
            )

        with col2:
            st.metric(
                label="Model R² Score",
                value=f"{metadata['metrics']['R2_Score'] * 100:.2f}%"
            )

        st.success(
            "House price prediction completed successfully!"
        )

        st.caption(
            "Note: This is an estimated price based on "
            "historical King County housing data. "
            "It is not a guaranteed market valuation."
        )

    except Exception as error:

        st.error(
            f"Prediction failed: {error}"
        )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.divider()

st.subheader("📈 Model Performance")

metrics = metadata["metrics"]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Mean Absolute Error (MAE)",
        f"${metrics['MAE']:,.2f}"
    )

with col2:
    st.metric(
        "Root Mean Squared Error (RMSE)",
        f"${metrics['RMSE']:,.2f}"
    )

with col3:
    st.metric(
        "R² Score",
        f"{metrics['R2_Score'] * 100:.2f}%"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "House Price Prediction System | "
    "Python • Scikit-learn • Linear Regression • Streamlit"
)
