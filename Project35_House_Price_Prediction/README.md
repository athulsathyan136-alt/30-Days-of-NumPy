This project implements a house price prediction model from scratch using NumPy.

The objective is to estimate house prices using property characteristics such as area, bedrooms, bathrooms, stories, parking, location-related features, and furnishing status.

## Dataset

Housing Price Prediction dataset:

https://www.kaggle.com/datasets/yasserh/housing-prices-dataset

Download `Housing.csv` and place it inside the `data/` directory.

The downloaded dataset is not included in this repository.

## Technologies

- Python
- NumPy
- CSV
- pathlib

## Machine Learning Algorithm

Multiple Linear Regression implemented from scratch using NumPy.

The model uses:
- Linear prediction
- Mean Squared Error
- Gradient descent
- Adam optimization
- L2 regularization
- Early stopping

## Data Processing

- Missing numerical value handling
- Numerical feature standardization
- Categorical feature encoding
- Target variable scaling
- Training, validation, and test splitting

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The model is also compared against a baseline that predicts the training-set average price.

## Project Structure

```text
Project35_House_Price_Prediction/
├── data/
├── outputs/
├── models/
├── main.py
├── README.md
└── requirements.txt
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Generated Files

- `outputs/training_history.csv`
- `outputs/test_predictions.csv`
- `outputs/evaluation_report.txt`
- `models/house_price_model.npz`

## Learning Outcomes

- Understanding regression problems
- Implementing multiple linear regression
- Understanding gradient descent and Adam
- Handling numerical and categorical data
- Feature standardization
- Target scaling
- Evaluating regression models
- Comparing a trained model with a baseline

## Author

Athul Sathyan

GitHub: https://github.com/athulsathyan136-alt