# Project 27 – Decoder-Only Transformer Using NumPy

## Overview
An educational GPT-style decoder-only Transformer forward pass implemented using NumPy.

The model processes a small sample sentence and demonstrates causal multi-head self-attention and next-token probability generation.

## Architecture
1. Token embeddings
2. Sinusoidal positional encoding
3. Causal multi-head self-attention
4. Residual connections
5. Layer normalization
6. Feed-forward networks
7. Vocabulary projection
8. Softmax probabilities

## Concepts
- Query, Key and Value
- Scaled dot-product attention
- Multi-head attention
- Causal masking
- Positional encoding
- Residual connections
- Layer normalization
- Feed-forward networks
- Next-token probability distributions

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
- `outputs/attention_weights.csv`
- `outputs/token_predictions.csv`
- `outputs/transformer_model.npz`

## Important limitation
The Transformer parameters are randomly initialized and are not trained. This project demonstrates the forward computation and architecture, not a functional language model.

## Learning objective
Understand how a decoder-only Transformer uses causal multi-head self-attention to process token sequences.

## Author
Athul Sathyan