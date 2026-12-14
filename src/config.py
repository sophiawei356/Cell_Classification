"""Configuration constants and dataclasses for cell classification."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

DATASET_HANDLE = "mohammad2012191/cells-types"
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
CROP_SIZE = 224
DEFAULT_STRIDE = 112


@dataclass
class TrainingConfig:
    """Hyperparameters and file paths for training and evaluation.

    Attributes:
        data_dir: Local directory containing ``data.csv`` and ``images/``.
            If ``None``, the dataset is downloaded via ``kagglehub``.
        test_size: Fraction of the dataset reserved for validation.
        random_state: Random seed for the stratified train/validation split.
        batch_size: Mini-batch size for training and validation DataLoaders.
        num_workers: Number of DataLoader worker processes (0 avoids worker
            multiprocessing crashes observed during multi-epoch training).
        learning_rate: Learning rate for the Adam optimizer.
        num_epochs: Maximum number of training epochs.
        early_stopping_patience: Stop training after this many consecutive
            epochs with decreasing validation accuracy.
        model_path: Output path for saving the best model checkpoint.
        plot_path: Optional path to save the training/validation curves image.
        show_plot: Whether to display the matplotlib figure interactively.
        window_size: Square sliding-window size in pixels for inference.
        stride: Sliding-window stride in pixels for inference.
        pretrained: Whether to initialize ViT and Swin with ImageNet weights.
    """

    data_dir: Optional[Path] = None
    test_size: float = 0.2
    random_state: int = 42
    batch_size: int = 8
    num_workers: int = 0
    learning_rate: float = 1e-4
    num_epochs: int = 5
    early_stopping_patience: int = 3
    model_path: Path = Path("vit_swin_cells_classifier.pth")
    plot_path: Optional[Path] = Path("training_curves.png")
    show_plot: bool = False
    window_size: int = CROP_SIZE
    stride: int = DEFAULT_STRIDE
    pretrained: bool = True
