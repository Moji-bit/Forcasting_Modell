# Time-Series Transformer

A compact PyTorch learning project demonstrating encoder–decoder Transformers for numerical time-series forecasting. It pairs a configurable sequence-to-sequence model with a self-contained training example using generated data. The implementation uses PyTorch’s `nn.Transformer`; it illustrates established architecture rather than introducing a new forecasting algorithm.

## What the project demonstrates

- Historical context encoding with multi-head self-attention, sinusoidal positional encoding and feed-forward layers.
- Causal decoder self-attention and cross-attention to encoded history.
- Teacher forcing using right-shifted targets with a zero-valued start token.
- Autoregressive, step-by-step multi-horizon point forecasting.
- Configurable input/output dimensions for univariate and multivariate experiments.

## Repository structure

| File | Purpose |
|---|---|
| `timeseries_transformer.py` | Model configuration, sinusoidal positional encoding, encoder/decoder and forecast head, training/inference helpers. |
| `train_example.py` | Synthetic data generation, sliding windows, five training epochs and a sample forecast. |

## Getting started

Use a Python environment supported by your installed PyTorch release. Install PyTorch using the appropriate instructions for your platform at https://pytorch.org/get-started/locally/ or, for a standard installation:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch
python train_example.py
```

The script selects CUDA when available and otherwise runs on CPU. It generates 3,000 noisy sinusoidal observations, trains on 96-step context windows to predict 24 future steps, and prints training loss and five predicted/target values. No external dataset, service or credentials are required.

## Tensor shapes

`src`: `[batch, context_length, input_size]`; `y_true`: `[batch, horizon, output_size]`. During training, `model(src, make_decoder_input(y_true))` returns a tensor with the same shape as the target. During inference, `model.predict(src, horizon=24)` generates forecasts without access to future target values. Keep context length and decoder horizon within `max_seq_len` and choose compatible model dimensions (even `d_model`, divisible by `nhead`).

## Scope and limitations

This is an educational example, not a validated production forecaster. The sample reports training loss and illustrates inference on an example drawn from the training loader. It does not include chronological train/validation/test splits, held-out accuracy measurements, baseline comparisons, uncertainty intervals, a fixed random seed, handling of missing observations or a model deployment workflow. Results vary between runs. For realistic evaluation, split chronologically before constructing windows and compare with simple forecasting baselines. No performance or generalization claims are made.

## Background and attribution

The model follows the established Transformer encoder–decoder design described in [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) and relies on [PyTorch](https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html). This repository is a learning implementation, not an official implementation of the cited paper. The example uses synthetic data generated at runtime. Third-party components retain their applicable licenses; no additional license grant is made here.
