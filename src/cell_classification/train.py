"""Training, validation, early stopping, and checkpoint management."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from cell_classification.config import TrainingConfig
from cell_classification.data import create_dataloaders, load_and_split_data, resolve_dataset_dir
from cell_classification.model import VitSwinConcat, get_device
from cell_classification.visualization import plot_training_history


@dataclass
class TrainingResult:
    """Summary returned after training and reloading the best checkpoint."""

    model: nn.Module
    device: torch.device
    class_names: List[str]
    label2idx: Dict[str, int]
    history: List[Dict[str, Any]]
    best_epoch: int
    best_validation_accuracy: float
    model_path: Path
    image_dir: Path


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    num_epochs: int,
) -> Tuple[float, float]:
    """Run one training epoch and return average loss and accuracy.

    Args:
        model: Model being trained.
        train_loader: Training DataLoader.
        criterion: Loss function.
        optimizer: Optimizer instance.
        device: Target compute device.
        epoch: Zero-based current epoch index.
        num_epochs: Total number of configured epochs.

    Returns:
        tuple: ``(average_training_loss, training_accuracy)``.
    """
    model.train()
    training_loss_sum = 0.0
    training_correct = 0
    training_samples = 0

    progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} - train")
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        training_loss_sum += loss.item() * batch_size
        training_correct += (logits.argmax(dim=1) == labels).sum().item()
        training_samples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return training_loss_sum / training_samples, training_correct / training_samples


def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    num_epochs: int,
) -> Tuple[float, float]:
    """Evaluate the model on the validation set.

    Args:
        model: Model to evaluate.
        val_loader: Validation DataLoader.
        criterion: Loss function.
        device: Target compute device.
        epoch: Zero-based current epoch index.
        num_epochs: Total number of configured epochs.

    Returns:
        tuple: ``(average_validation_loss, validation_accuracy)``.
    """
    model.eval()
    validation_loss_sum = 0.0
    validation_correct = 0
    validation_samples = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} - val"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            validation_loss_sum += loss.item() * batch_size
            validation_correct += (logits.argmax(dim=1) == labels).sum().item()
            validation_samples += batch_size

    return validation_loss_sum / validation_samples, validation_correct / validation_samples


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    class_names: List[str],
    label2idx: Dict[str, int],
    num_epochs: int = 5,
    early_stopping_patience: int = 3,
    model_path: Union[str, Path] = "vit_swin_cells_classifier.pth",
) -> Tuple[List[Dict[str, Any]], int, float]:
    """Train and validate the model with best-checkpoint saving and early stopping.

    Saves a checkpoint whenever validation accuracy matches or improves upon
    the best seen so far, stops early after ``early_stopping_patience``
    consecutive decreases in validation accuracy, and reloads the best
    checkpoint into ``model`` before returning.

    Args:
        model: Model to train.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        criterion: Loss function.
        optimizer: Optimizer instance.
        device: Target compute device.
        class_names: Ordered list of class names.
        label2idx: Mapping from class name to integer index.
        num_epochs: Maximum number of epochs to train.
        early_stopping_patience: Consecutive validation-accuracy drops before stopping.
        model_path: File path where the best checkpoint is saved.

    Returns:
        tuple: ``(history, best_epoch, best_validation_accuracy)``.
    """
    checkpoint_path = Path(model_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    best_validation_accuracy = float("-inf")
    previous_validation_accuracy = None
    consecutive_accuracy_drops = 0

    for epoch in range(num_epochs):
        training_loss, training_accuracy = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            num_epochs=num_epochs,
        )
        validation_loss, validation_accuracy = evaluate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            num_epochs=num_epochs,
        )

        history.append(
            {
                "epoch": epoch + 1,
                "training_loss": training_loss,
                "training_accuracy": training_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"training loss: {training_loss:.4f} | "
            f"training accuracy: {training_accuracy:.2%} | "
            f"validation loss: {validation_loss:.4f} | "
            f"validation accuracy: {validation_accuracy:.2%}"
        )

        if validation_accuracy >= best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "label2idx": label2idx,
                    "history": history,
                    "best_epoch": epoch + 1,
                    "best_validation_accuracy": best_validation_accuracy,
                },
                checkpoint_path,
            )
            print(
                f"Saved best model checkpoint from epoch {epoch + 1} "
                f"with validation accuracy {best_validation_accuracy:.2%}"
            )

        if (
            previous_validation_accuracy is not None
            and validation_accuracy < previous_validation_accuracy
        ):
            consecutive_accuracy_drops += 1
        else:
            consecutive_accuracy_drops = 0

        previous_validation_accuracy = validation_accuracy

        if consecutive_accuracy_drops >= early_stopping_patience:
            print(
                "Early stopping: validation accuracy decreased for "
                f"{early_stopping_patience} consecutive epochs."
            )
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    best_epoch = checkpoint["best_epoch"]
    best_checkpoint_accuracy = checkpoint["best_validation_accuracy"]
    print(
        f"Reloaded best weights from epoch {best_epoch} "
        f"(validation accuracy: {best_checkpoint_accuracy:.2%}) "
        "for sliding-window inference."
    )

    return history, best_epoch, best_checkpoint_accuracy


def run_training(config: TrainingConfig) -> TrainingResult:
    """Execute the full data preparation, model training, and plotting pipeline.

    Args:
        config: Training configuration and paths.

    Returns:
        TrainingResult: Trained model (with best weights loaded) and run metadata.
    """
    dataset_dir = resolve_dataset_dir(config.data_dir)
    split = load_and_split_data(
        dataset_dir=dataset_dir,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    train_loader, val_loader = create_dataloaders(
        split=split,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        crop_size=config.window_size,
    )

    device = get_device()
    print("Using device:", device)
    print(f"Training batches: {len(train_loader)} | Validation batches: {len(val_loader)}")

    model = VitSwinConcat(
        num_classes=len(split.class_names),
        pretrained=config.pretrained,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    print(f"Combined feature size: {model.classifier.in_features}")
    print(f"Number of output classes: {model.classifier.out_features}")

    history, best_epoch, best_accuracy = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        class_names=split.class_names,
        label2idx=split.label2idx,
        num_epochs=config.num_epochs,
        early_stopping_patience=config.early_stopping_patience,
        model_path=config.model_path,
    )

    if config.plot_path is not None or config.show_plot:
        plot_training_history(
            history=history,
            output_path=config.plot_path,
            show=config.show_plot,
        )

    return TrainingResult(
        model=model,
        device=device,
        class_names=split.class_names,
        label2idx=split.label2idx,
        history=history,
        best_epoch=best_epoch,
        best_validation_accuracy=best_accuracy,
        model_path=Path(config.model_path),
        image_dir=split.image_dir,
    )
