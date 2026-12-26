
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "house_data.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "price"

FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
]


def load_and_clean_data():
    print("\n[1/6] Loading dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place house_data.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df = df[required_columns].copy()

    for column in required_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.drop_duplicates(inplace=True)

    # Price must be positive.
    df = df[df[TARGET] > 0]

    # Remove clearly invalid property records.
    df = df[
        (df["bedrooms"] >= 0)
        & (df["bathrooms"] >= 0)
        & (df["sqft_living"] > 0)
        & (df["sqft_lot"] > 0)
        & (df["floors"] > 0)
        & (df["grade"] > 0)
    ]

    df.dropna(subset=[TARGET], inplace=True)

    if len(df) < 100:
        raise ValueError("Not enough valid records to train the model.")

    print(f"Rows after cleaning: {len(df):,}")
    print(f"Columns used: {len(required_columns)}")

    df.to_csv(OUTPUT_DIR / "cleaned_house_data.csv", index=False)

    return df


def explore_data(df):
    print("\n[2/6] Exploring the dataset...")

    print("\nDataset information:")
    print(df.describe().round(2))

    print("\nMissing values:")
    print(df.isnull().sum())

    # House price distribution
    plt.figure(figsize=(9, 5))
    plt.hist(df[TARGET], bins=50, edgecolor="black")
    plt.title("Distribution of House Prices")
    plt.xlabel("House Price (USD)")
    plt.ylabel("Number of Houses")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_distribution.png")
    plt.close()

    # Living area vs price
    plt.figure(figsize=(9, 5))
    plt.scatter(df["sqft_living"], df[TARGET], alpha=0.25)
    plt.title("Living Area vs House Price")
    plt.xlabel("Living Area (sq ft)")
    plt.ylabel("House Price (USD)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "living_area_vs_price.png")
    plt.close()

    # Correlation heatmap
    import seaborn as sns

    plt.figure(figsize=(13, 9))
    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Housing Dataset Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()


def train_model(df):
    print("\n[3/6] Splitting the dataset...")

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print(f"Training records: {len(X_train):,}")
    print(f"Testing records: {len(X_test):,}")

    print("\n[4/6] Training Linear Regression...")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ]
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test


def evaluate_model(model, X_test, y_test):
    print("\n[5/6] Evaluating the model...")

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\n========== MODEL PERFORMANCE ==========")
    print(f"MAE  : ${mae:,.2f}")
    print(f"RMSE : ${rmse:,.2f}")
    print(f"R²   : {r2:.4f}")
    print("=======================================")

    metrics = {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2_Score": round(float(r2), 4)
    }

    with open(OUTPUT_DIR / "model_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # Actual vs predicted chart
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.3)

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.title("Actual vs Predicted House Prices")
    plt.xlabel("Actual Price (USD)")
    plt.ylabel("Predicted Price (USD)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png")
    plt.close()

    return metrics


def save_model(model, df, metrics):
    print("\n[6/6] Saving model and project information...")

    model_path = MODEL_DIR / "house_price_model.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "features": FEATURES,
        "medians": {
            key: float(value)
            for key, value in df[FEATURES].median().items()
        },
        "minimums": {
            key: float(value)
            for key, value in df[FEATURES].min().items()
        },
        "maximums": {
            key: float(value)
            for key, value in df[FEATURES].max().items()
        },
        "metrics": metrics
    }

    with open(MODEL_DIR / "model_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nModel saved: {model_path}")
    print("Metadata saved successfully.")


def main():
    print("\n======================================")
    print("     HOUSE PRICE PREDICTION SYSTEM")
    print("======================================")

    df = load_and_clean_data()
    explore_data(df)

    model, X_test, y_test = train_model(df)
    metrics = evaluate_model(model, X_test, y_test)

    save_model(model, df, metrics)

    print("\nTraining completed successfully!")
    print("Check the models and outputs folders.")


if __name__ == "__main__":
    main()
