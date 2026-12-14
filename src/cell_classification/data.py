"""Dataset download, splitting, transforms, and DataLoader utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from cell_classification.config import (
    CROP_SIZE,
    DATASET_HANDLE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


@dataclass
class DatasetSplit:
    """Container for stratified train/validation metadata and label mappings."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    image_dir: Path
    class_names: List[str]
    label2idx: Dict[str, int]
    idx2label: Dict[int, str]


def download_dataset(dataset_handle: str = DATASET_HANDLE) -> Path:
    """Download the latest dataset version from KaggleHub.

    Args:
        dataset_handle: KaggleHub dataset identifier.

    Returns:
        Path: Local directory containing the downloaded dataset files.
    """
    import kagglehub

    path = Path(kagglehub.dataset_download(dataset_handle))
    print("Path to dataset files:", path)
    return path


def resolve_dataset_dir(data_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a local dataset directory or download it via KaggleHub.

    Args:
        data_dir: Optional path to a local directory with ``data.csv`` and ``images/``.

    Returns:
        Path: Validated dataset directory path.
    """
    if data_dir is not None:
        resolved = Path(data_dir)
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {resolved}")
        return resolved
    return download_dataset()


def load_and_split_data(
    dataset_dir: Union[str, Path],
    test_size: float = 0.2,
    random_state: int = 42,
    verbose: bool = True,
) -> DatasetSplit:
    """Load ``data.csv``, build class-index mappings, and perform a stratified split.

    Args:
        dataset_dir: Root directory containing ``data.csv`` and ``images/``.
        test_size: Fraction of samples reserved for validation.
        random_state: Random seed for reproducible splitting.
        verbose: Whether to print class mappings and split distributions.

    Returns:
        DatasetSplit: Stratified train/validation DataFrames and label mappings.
    """
    dataset_path = Path(dataset_dir)
    csv_path = dataset_path / "data.csv"
    image_dir = dataset_path / "images"

    df = pd.read_csv(csv_path)
    df["cell_type"] = df["cell_type"].astype(str)

    class_names = sorted(df["cell_type"].unique().tolist())
    label2idx = {label: index for index, label in enumerate(class_names)}
    idx2label = {index: label for label, index in label2idx.items()}

    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["cell_type"],
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    if verbose:
        print("Classes:", label2idx)
        print(f"Training samples: {len(train_df)} | Validation samples: {len(val_df)}")
        print(
            "Training class distribution:\n",
            train_df["cell_type"].value_counts(normalize=True).sort_index(),
        )
        print(
            "Validation class distribution:\n",
            val_df["cell_type"].value_counts(normalize=True).sort_index(),
        )

    return DatasetSplit(
        train_df=train_df,
        val_df=val_df,
        image_dir=image_dir,
        class_names=class_names,
        label2idx=label2idx,
        idx2label=idx2label,
    )


def build_transforms(crop_size: int = CROP_SIZE) -> Tuple[T.Compose, T.Compose]:
    """Create training and validation image transforms without resizing.

    Training uses random cropping and horizontal flipping; validation uses
    center cropping. Both normalize with ImageNet channel statistics.

    Args:
        crop_size: Square crop dimension in pixels.

    Returns:
        tuple: ``(train_transform, val_transform)``.
    """
    train_transform = T.Compose(
        [
            T.RandomCrop(crop_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_transform = T.Compose(
        [
            T.CenterCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def build_patch_transform() -> T.Compose:
    """Create normalization transform applied to sliding-window patches."""
    return T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class CellDataset(Dataset):
    """PyTorch Dataset for biomedical cell images."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: Union[str, Path],
        label2idx: Dict[str, int],
        transform: Optional[Callable] = None,
    ) -> None:
        """Initialize a cell-image dataset from metadata.

        Args:
            dataframe: Table containing each image ID and cell-type label.
            image_dir: Directory containing the PNG image files.
            label2idx: Mapping from cell-type names to integer class labels.
            transform: Optional preprocessing callable applied to each image.
        """
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.label2idx = label2idx
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of image-label samples in the dataset.

        Returns:
            int: Number of rows in the dataset metadata.
        """
        return len(self.dataframe)

    def __getitem__(self, index: int) -> Tuple[object, int]:
        """Load and preprocess one image-label sample.

        Args:
            index: Zero-based row position of the requested sample.

        Returns:
            tuple: The processed image and its integer class label.
        """
        row = self.dataframe.iloc[index]
        image_path = self.image_dir / f"{row['id']}.png"

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)

        label = self.label2idx[row["cell_type"]]
        return image, label


def create_dataloaders(
    split: DatasetSplit,
    batch_size: int = 8,
    num_workers: int = 0,
    crop_size: int = CROP_SIZE,
) -> Tuple[DataLoader, DataLoader]:
    """Build training and validation DataLoaders from a dataset split.

    Args:
        split: Stratified train/validation split and label metadata.
        batch_size: Mini-batch size.
        num_workers: Number of worker processes (defaults to 0).
        crop_size: Crop size passed to training and validation transforms.

    Returns:
        tuple: ``(train_loader, val_loader)``.
    """
    train_transform, val_transform = build_transforms(crop_size=crop_size)
    train_dataset = CellDataset(
        split.train_df,
        split.image_dir,
        split.label2idx,
        transform=train_transform,
    )
    val_dataset = CellDataset(
        split.val_df,
        split.image_dir,
        split.label2idx,
        transform=val_transform,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
