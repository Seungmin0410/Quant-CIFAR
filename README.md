# Quantized CIFAR-10 ResNet18 (PyTorch)

This project implements a quantized ResNet18 model for CIFAR-10 using symmetric per-tensor fake quantization and the Straight-Through Estimator (STE). Bit precision can be configured per layer via selectable bit schedules.

---

## Features

- CIFAR-10 training and evaluation
- Symmetric per-tensor FakeQuant modules
- Straight-Through Estimator (STE) for backward pass
- Configurable bit schedules:
  - `all4`, `edge8`, `all8`, `fp32`
- ResNet18 adapted for CIFAR-10 (32×32 input)
- Automatic CPU/GPU selection

---

## Installation

### 1) Create virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```
