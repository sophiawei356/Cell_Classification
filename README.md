# Cell Classification (ViT-B/16 + Swin-T with Sliding-Window Inference)

## Overview

Biomedical cell images (~700×500) are classified without resizing (preserving cellular morphology) using a feature-concatenation ensemble of pretrained **ViT-B/16** and **Swin-T** backbones (`768 + 768 = 1536` features):

- **Training**: `RandomCrop(224)` + `RandomHorizontalFlip()` + ImageNet normalization
- **Validation**: `CenterCrop(224)` + ImageNet normalization
- **Early Stopping & Checkpointing**: Saves the best checkpoint by validation accuracy, stops after 3 consecutive validation-accuracy decreases, reloads the best weights, and plots training/validation accuracy and loss curves
- **Inference**: Slides a `224×224` window (default stride `112`, covering image edges) across the full image and averages softmax probabilities across patches

## Project Structure

```text
Cell_Classification/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py            # CLI entrypoint (`cell-classify` / `python -m src`)
│   ├── config.py         # Constants and TrainingConfig dataclass
│   ├── data.py           # KaggleHub download, stratified split, transforms, CellDataset, DataLoaders
│   ├── inference.py      # Sliding-window geometry, checkpoint loading, full-image inference
│   ├── model.py          # VitSwinConcat and device selection (CUDA / MPS / CPU)
│   ├── train.py          # Epoch loops, early stopping, best-checkpoint saving & reload
│   └── visualization.py  # Side-by-side accuracy & loss curve plotting
└── tests/
    └── test_cell_classification.py
```

## Setup

From the project root directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

## Usage

After installing with `pip install -e .`, use the `cell-classify` command (or `python3 -m src` from the project root):

### 1. Full Pipeline (Train + Plot + Sliding-Window Inference)

```bash
cell-classify run
```

With a local dataset directory and custom image:

```bash
cell-classify run --data-dir /path/to/cells-types --image /path/to/cells-types/images/5.png
```

### 2. Train Only

```bash
cell-classify train --epochs 5 --batch-size 8 --lr 1e-4 --model-path vit_swin_cells_classifier.pth
```

### 3. Sliding-Window Inference from a Saved Checkpoint

```bash
cell-classify infer --checkpoint vit_swin_cells_classifier.pth --image /path/to/image.png --window-size 224 --stride 112
```

## Local Run Performance

Default `cell-classify run` benchmark executed locally:

- **Hardware / Backend**: Apple M3 Max GPU (`mps`), PyTorch 2.15.0
- **Configuration**: `epochs=5`, `batch_size=8`, `lr=1e-4`, `early_stopping_patience=3`, 80/20 stratified split (`seed=42`)
- **Classes**: `astro`, `cort`, `shsy5y`
- **Best Checkpoint**: **Epoch 4** with **99.61%** validation accuracy and **0.0184** validation loss (reloaded for inference after a slight dip at Epoch 5)

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy |
| :---: | :-----------: | :---------------: | :-------------: | :-----------------: |
| 1     | 0.1189        | 95.64%            | 0.1740          | 95.74%              |
| 2     | 0.0855        | 97.87%            | 0.0279          | 99.22%              |
| 3     | 0.0563        | 98.50%            | 0.0278          | 99.42%              |
| **4 (best)** | **0.0460** | **98.74%** | **0.0184** | **99.61%** |

> Validation accuracy is slightly higher than training accuracy because training applies `RandomCrop(224)` and `RandomHorizontalFlip()`, whereas validation evaluates `CenterCrop(224)` in `eval()` mode.

### Sample Sliding-Window Inference (`images/5.png`)

- **Grid**: 24 overlapping `224×224` patches (`stride=112`, covering image edges)
- **Averaged Probabilities**: `{'astro': 6.66e-06, 'cort': 0.999992, 'shsy5y': 1.13e-06}`
- **Predicted Class**: `cort`

## Running Tests

```bash
python3 -m unittest discover -s tests -p "test_cell_classification.py" -v
```
