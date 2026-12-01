# Project 28 – Mini GPT-Style Transformer Training Using NumPy

## Overview
A small decoder-only Transformer language model trained from scratch using NumPy.

The model learns character-level next-token prediction from a small text dataset and generates new character sequences.

## Architecture
- Character-level tokenization
- Trainable token embeddings
- Trainable positional embeddings
- Causal self-attention
- Residual connections
- Layer normalization
- Feed-forward network
- Vocabulary output projection
- Softmax and cross-entropy loss

## Training
- Manual backpropagation through the Transformer
- Gradient clipping
- Adam optimizer
- Sliding-window next-character prediction
- Autoregressive text generation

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
- `outputs/generated_text.txt`
- `outputs/mini_gpt_model.npz`

## Limitations
This is a small educational model with one attention head, one Transformer block, a short context window, and a tiny training corpus. It is not a production GPT model and cannot generate general-purpose language.

## Learning objectives
Understand how a decoder-only Transformer learns next-token prediction, how gradients flow through attention, and how Adam trains its parameters.

## Author
Athul Sathyan