# Project 30 – Industrial AI Anomaly Detection System Using NumPy

## Overview

An end-to-end industrial anomaly detection system built using NumPy and a neural network Autoencoder.

The system learns normal machine sensor behaviour and identifies unusual sensor patterns using reconstruction error.

## Sensor Features

- Temperature
- Vibration
- Pressure
- Current
- Voltage

## Model Architecture

5 → 8 → 3 → 8 → 5

The encoder compresses the input into a latent representation. The decoder reconstructs the original sensor readings.

## Key Features

- Synthetic industrial sensor data generation
- Normal and anomalous data
- Training and validation separation
- Feature standardization
- Autoencoder from scratch
- Forward propagation
- Manual backpropagation
- Adam optimization
- Gradient clipping
- Early stopping
- Reconstruction error
- Anomaly threshold selection
- Accuracy, precision, recall and F1 score
- Model checkpoint saving
- Prediction report generation

## Technologies

- Python
- NumPy
- CSV
- Neural networks
- Autoencoders

## Run the Project

```bash
python -m pip install -r requirements.txt
python main.py
```

## Outputs

- `models/best_autoencoder.npz`
- `outputs/predictions.csv`
- `outputs/training_history.csv`
- `outputs/evaluation_summary.txt`

## Important Note

This is an educational project using synthetic sensor data. The generated anomalies are artificial and the model has not been validated on real industrial equipment.

## Learning Outcome

Implemented an end-to-end anomaly detection pipeline using NumPy, including neural network training, reconstruction-based detection, model evaluation and checkpointing.