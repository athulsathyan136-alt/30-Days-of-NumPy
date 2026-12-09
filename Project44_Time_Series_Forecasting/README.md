# Project 44 – Time Series Forecasting Using NumPy

## Overview
A daily energy-demand forecasting project built using NumPy from scratch. The project explores historical patterns and predicts future energy demand using linear regression.

## Objectives
- Generate and clean time series data.
- Understand trend and seasonality.
- Create lag and rolling-average features.
- Split data chronologically.
- Standardize features without data leakage.
- Implement linear regression using gradient descent.
- Evaluate forecasting performance against a baseline.

## Technologies
- Python
- NumPy
- Matplotlib

## Dataset
Three years of synthetic daily energy-demand observations, including artificially introduced missing and invalid values.

## Features
1. Lag 1, lag 7, and lag 14.
2. Seven-day rolling average.
3. Weekly seasonal features.
4. Yearly seasonal features.
5. Long-term trend.

## Machine Learning
Linear Regression implemented from scratch using NumPy, gradient descent, and early stopping.

## Evaluation
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Persistence baseline comparison

## Outputs
- `forecast_results.csv`
- `demand_trend.png`
- `actual_vs_predicted.png`
- `training_loss.png`
- `forecasting_report.txt`

## Run
```bash
python main.py
```

## Important Note
This project uses synthetic data for educational purposes. Its predictions are not real-world energy forecasts.
