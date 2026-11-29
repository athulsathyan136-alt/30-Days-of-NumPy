# Project 24 – Bidirectional RNN Using NumPy

## Overview
An educational Bidirectional Recurrent Neural Network implemented from scratch using NumPy for binary sequence classification.

## Features
- Synthetic sequence dataset
- Forward recurrent network
- Backward recurrent network
- Hidden-state concatenation
- Softmax classification
- Cross-entropy loss
- Backpropagation through both directions
- Gradient clipping
- Gradient descent
- Test accuracy evaluation
- Model and prediction saving

## Architecture
- Input size: 1
- Hidden size per direction: 8
- Combined hidden representation: 16
- Output size: 2
- Sequence length: 5

## Technologies
- Python
- NumPy

## Run
```bash
python -m pip install -r requirements.txt
python main.py
```

## Learning Outcomes
Understand bidirectional sequence processing, forward and backward hidden states, representation concatenation, and recurrent backpropagation.

## Limitations
This is a small educational BiRNN trained on synthetic data. It is not a production sequence-processing system.