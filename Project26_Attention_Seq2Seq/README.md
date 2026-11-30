# Project 26 – Attention-Based Seq2Seq Using NumPy

## Overview
An educational attention-based Sequence-to-Sequence model implemented from scratch using NumPy.

The model learns to reverse sequences of letters using an Encoder RNN, Decoder RNN, and additive attention.

## Example
- Input: A B C D
- Expected output: D C B A

## Architecture
1. Encoder reads the input sequence.
2. Encoder stores every hidden state.
3. Decoder generates a hidden state at each output step.
4. Additive attention calculates scores between the decoder state and encoder states.
5. Softmax converts scores into attention weights.
6. A context vector is calculated as a weighted sum of encoder states.
7. The output layer predicts the next token.

## Concepts
- Encoder–Decoder architecture
- Recurrent Neural Networks
- Additive (Bahdanau-style) attention
- Attention scores and weights
- Context vectors
- Teacher forcing
- Autoregressive inference
- Softmax and cross-entropy
- Backpropagation through attention
- Backpropagation Through Time
- Gradient clipping

## Technologies
- Python
- NumPy
- CSV
- pathlib

## Run
```bash
python -m pip install -r requirements.txt
python main.py
```

## Outputs
- `outputs/training_loss.csv`
- `outputs/predictions.csv`
- `outputs/attention_weights.csv`
- `outputs/attention_seq2seq_model.npz`

## Limitations
This is a small educational model trained on fixed-length synthetic sequences. It does not include padding, variable-length batching, beam search, or production translation capabilities.

The test set is independently generated from the same small sequence domain, so some exact sequences may occur in both training and test data.

## Learning objective
Understand how attention lets a decoder use information from different encoder positions at every output step.

## Author
Athul Sathyan