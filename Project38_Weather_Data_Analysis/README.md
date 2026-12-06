# Project 38 – Weather Data Analysis Using NumPy

## Overview

A Python-based weather data analysis project that uses NumPy to process 365 days of simulated weather observations.

The system analyzes temperature, humidity, rainfall, and wind speed to identify weather patterns and monthly trends.

## Objectives

- Generate 365 days of weather data.
- Calculate average, minimum, and maximum temperatures.
- Calculate temperature standard deviation.
- Analyze monthly weather trends.
- Identify hot days and heavy rainfall days.
- Calculate average humidity and wind speed.
- Identify hottest, coldest, and wettest months.
- Export daily and monthly analysis reports.

## Technologies

- Python
- NumPy
- CSV
- pathlib
- datetime

## Project Structure

```text
Project38_Weather_Data_Analysis/
│
├── data/
│   └── weather_data.csv
│
├── outputs/
│   ├── daily_weather_analysis.csv
│   ├── monthly_weather_summary.csv
│   └── weather_report.txt
│
├── main.py
├── README.md
└── requirements.txt
```

## Installation

```bash
python -m pip install -r requirements.txt
```

## Execution

```bash
python main.py
```

## NumPy Concepts Practiced

- NumPy arrays
- Array creation
- Vectorized operations
- Boolean indexing
- Boolean masks
- `np.mean()`
- `np.median()`
- `np.std()`
- `np.sum()`
- `np.max()`
- `np.min()`
- `np.where()`
- `np.argmax()`
- `np.argmin()`
- `np.argsort()`

## Outputs

The project generates:

- Daily weather analysis CSV.
- Monthly weather summary CSV.
- Final weather report.

## Dataset

The dataset is generated using NumPy and contains simulated educational weather observations for 365 days. It does not represent actual recorded weather.

## Learning Outcome

This project demonstrates how NumPy can efficiently analyze numerical datasets, calculate statistics, filter observations, and identify patterns.

## Disclaimer

This is an educational data-analysis project, not an operational weather forecasting system.