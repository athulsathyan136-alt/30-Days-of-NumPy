# Project 31 – Energy Consumption Forecasting Using NumPy

## Overview

An energy consumption forecasting system built from scratch using NumPy.

The project uses historical electricity consumption, temperature, and time-based features to predict future energy demand.

## Dataset

- 90 days of hourly observations
- 2,160 observations
- Electricity consumption
- Outside temperature
- Synthetic educational data

## Features

- Lag 1, Lag 2, Lag 3 and Lag 24
- Hour-of-day sine and cosine
- Day-of-week sine and cosine
- Temperature

## Neural Network Architecture

9 → 32 → 16 → 1

- Input layer: 9 features
- Hidden layer 1: 32 neurons with ReLU
- Hidden layer 2: 16 neurons with ReLU
- Output layer: 1 energy consumption prediction

## Machine Learning Concepts

- Time-series feature engineering
- Chronological train/validation/test split
- Feature standardization
- Neural networks from scratch
- Forward propagation
- Backpropagation
- Mean squared error
- Adam optimization
- Gradient clipping
- Early stopping
- MAE, RMSE and R²
- Recursive 24-hour forecasting

## Technologies

- Python
- NumPy
- CSV

## Project Structure

```text
Project31_Energy_Consumption_Forecasting/
├── data/
│   └── energy_data.csv
├── outputs/
│   ├── test_predictions.csv
│   ├── 24_hour_forecast.csv
│   ├── training_history.csv
│   └── evaluation_summary.txt
├── models/
│   └── best_energy_model.npz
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

## Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² score

## Forecasting

The system generates a recursive 24-hour energy consumption forecast.

## Important Note

This project uses synthetic educational data. It is not a validated electricity demand forecasting service.

## Learning Outcome

Implemented a time-series forecasting pipeline using NumPy, including feature engineering, neural network training, evaluation, and future prediction.