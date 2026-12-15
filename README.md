# microgpt-cuda

A GPU-accelerated PyTorch CUDA port of Andrej Karpathy's `microgpt`, preserving the original minimal Transformer architecture, parameter layout, and training dynamics while running vectorized mini-batch training and inference on CUDA GPUs.

## Original Work & Attribution

This repository is directly adapted from Andrej Karpathy's pure-Python `microgpt` implementation:

- **Original Gist:** [karpathy/microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) — *"The most atomic way to train and run inference for a GPT in pure, dependency-free Python."*
- **Dataset (`names.txt`):** [karpathy/makemore](https://github.com/karpathy/makemore) — automatically downloaded as `input.txt` on the first run if not already present.

All credit for the original algorithm, educational design, and dataset goes to **Andrej Karpathy**.

## What Changed

While the original Gist implements a scalar `Value` autograd engine in pure Python, `microgpt-cuda` moves computation to PyTorch tensors on CUDA (`cuda` with automatic `cpu` fallback) while keeping the exact same `4,192`-parameter GPT architecture:

- **Model Architecture (unchanged):**
  - `n_layer = 1`, `n_embd = 16`, `block_size = 16`, `n_head = 4` (`head_dim = 4`)
  - Character-level tokenizer (`vocab_size = 27` including `BOS`)
  - `RMSNorm`, causal multi-head self-attention, residual connections, and `ReLU` MLP
  - Normal parameter initialization (`std = 0.08`)
- **GPU Optimizations:**
  - Pre-encodes and pads all documents directly into GPU memory (`X`, `Y` tensors) to eliminate host-to-device transfer overhead during training.
  - Vectorized mini-batch training (`batch_size = 64`, `F.cross_entropy(..., ignore_index=-100)`).
  - `torch.optim.Adam` (`lr = 0.01`, `betas = (0.85, 0.99)`, `eps = 1e-8`) with linear learning-rate decay (`num_steps = 100000`, configurable in `microgpt.py`).
  - `torch.no_grad()` autoregressive sampling with temperature `0.5` using `torch.multinomial`.

## Setup & Usage

### 1. Create a virtual environment and install PyTorch (CUDA)

> **Note for NVIDIA RTX 50-series (Blackwell, `sm_120`):** PyTorch wheels built with **CUDA 12.8 (`cu128`)** or newer are required.

Using `uv`:

```powershell
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
```

Or using standard `pip`:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 2. Run training & inference

```powershell
.\.venv\Scripts\python.exe microgpt.py
```

On the first run, `microgpt.py` automatically downloads `names.txt` to `input.txt` if it is not already in the working directory, trains on GPU, and prints 20 generated names.
