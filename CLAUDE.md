# MNIST Handwritten Digit Classifier — Claude Code Context

## Project Overview

Spec-Driven Development (SDD) project to build a fully-connected (dense) neural network
for MNIST handwritten digit classification using PyTorch. The model accepts 28×28 grayscale
images (flattened to 784-dim vectors) and classifies them into digits 0–9.

## Development Approach

This project follows **Spec-Driven Development**:
1. `SPEC.md` is the single source of truth. Read it before writing any code.
2. Never change behaviour without updating `SPEC.md` first.
3. If a spec section is ambiguous, ask for clarification before implementing.
4. Implement one component at a time; verify before moving to the next.

## Repository Layout (target)

```
.
├── CLAUDE.md           # This file — Claude's project context
├── SPEC.md             # Authoritative specification
├── config.yaml         # All hyperparameters and run settings
├── model.py            # Network architecture
├── data.py             # MNIST data loading and preprocessing
├── train.py            # Training + validation loop
├── evaluate.py         # Test-set evaluation and metrics
├── tune.py             # Hyperparameter tuning pipeline
├── tests/
│   └── test_model.py   # pytest unit tests
└── outputs/            # Saved checkpoints, logs, results (git-ignored)
```

## Technology Stack

- **Language:** Python 3.11+ with full type hints
- **Framework:** PyTorch (no external model libraries such as timm or huggingface)
- **Data:** torchvision MNIST dataset
- **Config:** YAML config file loaded at startup; all magic numbers live there
- **Tests:** pytest

## Coding Conventions

- All hyperparameters and paths come from `config.yaml` — no hard-coded values in `.py` files.
- Type hints on every function signature.
- No raw Python loops over individual batch elements (use tensor operations).
- Modules must be importable independently (no side effects at import time).
- Keep model, data loading, training, evaluation, and tuning in separate files.

## Key Constraints

- Dense (fully-connected) layers only — no Conv2d, no attention.
- PyTorch only — no sklearn, keras, or other ML frameworks.
- Data normalization parameters must match SPEC.md exactly.

## Implementation Order

When implementing from the spec, follow this order and commit after each:
1. `config.yaml` — all settings defined before any code
2. `data.py` — data loading and splits
3. `model.py` — network architecture
4. `train.py` — training + validation loop
5. `evaluate.py` — test-set evaluation
6. `tune.py` — hyperparameter tuning
7. `tests/test_model.py` — unit tests

## Running the Project (target commands)

```bash
# Train
python train.py --config config.yaml

# Evaluate on test set
python evaluate.py --config config.yaml --checkpoint outputs/best_model.pt

# Hyperparameter tuning
python tune.py --config config.yaml

# Run tests
pytest tests/
```

## Acceptance Gate

Do not consider the project complete until `pytest tests/` passes and the test-set
accuracy meets the threshold in SPEC.md.
