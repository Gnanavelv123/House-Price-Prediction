
# House Price Prediction System

An end-to-end Machine Learning project that predicts house prices using property features and Linear Regression.

## Project Overview

This application uses housing data from King County, USA, to estimate house prices based on property characteristics.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Model

Linear Regression

## Features Used

- Bedrooms
- Bathrooms
- Living area
- Lot area
- Floors
- Waterfront
- View
- House condition
- Construction grade
- Year built
- Year renovated
- Latitude and longitude
- Nearby house and lot areas

## Dataset

King County House Sales Prediction Dataset:

https://www.kaggle.com/datasets/harlfoxem/housesalesprediction

Download `kc_house_data.csv`, rename it to `house_data.csv`, and place it inside the `data` folder.

The dataset is not included in this repository.

## Project Structure

```text
House-Price-Prediction/
├── data/
├── models/
├── outputs/
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd House-Price-Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset in `data/house_data.csv`.

## Train the Model

```bash
python train_model.py
```

## Run the Application

```bash
streamlit run app.py
```

## Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Actual evaluation results are generated after training and saved in the outputs folder.

## Limitations

- The dataset represents properties in King County, USA.
- Predictions are estimates, not guaranteed market prices.
- Linear Regression may not capture every complex relationship in housing prices.

## Future Improvements

- Experiment with Random Forest and other regression algorithms.
- Improve feature engineering.
- Add interactive location selection.
- Deploy the application online.

## Author

Gnanavel

GitHub: https://github.com/Gnanavelv123
