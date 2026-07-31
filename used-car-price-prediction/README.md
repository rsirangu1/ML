# Used Car Price Prediction

A machine learning project to predict the resale price of used cars based on attributes such as brand, model, year, mileage, engine specs, and ownership history.

## Project Structure

```
used-car-price-prediction/
├── data/
│   └── used_cars.csv                                  # Raw dataset
├── notebooks/
│   └── used_car_price_prediction.py                   # EDA, feature engineering, and model training
├── reports/
│   └── Used_Car_Price_Prediction_Final_Report.docx     # Final write-up
└── requirements.txt
```

## Overview

The dataset contains ~7,250 used car listings with features including manufacturing year, kilometers driven, fuel type, transmission, engine, power, seats, and price (target variable, in INR lakhs).

### Approach

1. **EDA & Cleaning** — handled missing values (median imputation grouped by Brand/Model), removed outliers (e.g. erroneous 6.5M km entry), log-transformed skewed features (`Kilometers_Driven`, `Price`).
2. **Feature Engineering** — extracted `Brand` and `Model` from the raw `Name` field, one-hot encoded categorical variables.
3. **Modeling** — compared Linear Regression, Ridge, Lasso, Decision Tree, and Random Forest (with hyperparameter tuning via `GridSearchCV`).
4. **Result** — Ridge Regression gave the best generalization (Test R² ≈ 0.895, Test RMSE ≈ 3.61 lakhs), balancing accuracy with robustness to multicollinearity from the many one-hot encoded features.

See [reports/Used_Car_Price_Prediction_Final_Report.docx](reports/Used_Car_Price_Prediction_Final_Report.docx) for the full analysis and business recommendations.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python notebooks/used_car_price_prediction.py
```

Note: the script originally referenced Google Colab file paths — update the `data = pd.read_csv(...)` path to `data/used_cars.csv` before running locally.
