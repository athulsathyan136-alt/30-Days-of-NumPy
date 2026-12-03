# Project 32 – Real-World Energy Consumption Analysis and ML Model Comparison

## Overview

A real-world household energy consumption forecasting project using the UCI Individual Household Electric Power Consumption dataset.

The project processes minute-level measurements into hourly readings, engineers time-series features, and compares three forecasting approaches.

## Dataset

Source: UCI Machine Learning Repository

Individual Household Electric Power Consumption

https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

## Models

1. Persistence Baseline
2. Linear Regression using NumPy
3. Neural Network using NumPy

## Features

- Historical consumption lags
- Hour-of-day cyclical features
- Day-of-week cyclical features

## Techniques

- Missing-value handling
- Hourly aggregation
- Time-series feature engineering
- Chronological data splitting
- Standardization
- Linear regression
- Neural network from scratch
- Forward propagation
- Backpropagation
- Adam optimization
- Early stopping
- Recursive forecasting

## Evaluation Metrics

- MAE
- RMSE
- R²

## Technologies

- Python
- NumPy
- CSV
- UCI Machine Learning Repository

## Run

```bash
python -m pip install -r requirements.txt
python main.py
```

## Outputs

- Hourly energy dataset
- Model comparison report
- Test predictions
- 24-hour forecast
- Training history
- Saved model parameters

## Important Notes

The project forecasts hourly average global active power in kW. Missing hourly observations are interpolated. Future forecasts use recursive predictions and are educational estimates, not operational electricity demand forecasts.

## Learning Outcome

Developed an end-to-end real-world time-series forecasting pipeline and compared a baseline, linear regression model, and neural network implemented using NumPy.