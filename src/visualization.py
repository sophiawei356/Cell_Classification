"""Plotting utilities for training and validation metrics."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt


def plot_training_history(
    history: List[Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot training and validation accuracy and loss curves side by side.

    Args:
        history: List of per-epoch metric dictionaries containing ``epoch``,
            ``training_accuracy``, ``validation_accuracy``, ``training_loss``,
            and ``validation_loss``.
        output_path: Optional file path to save the rendered figure.
        show: Whether to display the figure interactively with ``plt.show()``.
    """
    if not history:
        raise ValueError("Cannot plot an empty training history.")

    epochs = [record["epoch"] for record in history]
    training_accuracies = [record["training_accuracy"] * 100 for record in history]
    validation_accuracies = [record["validation_accuracy"] * 100 for record in history]
    training_losses = [record["training_loss"] for record in history]
    validation_losses = [record["validation_loss"] for record in history]

    figure, (accuracy_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 4))

    accuracy_axis.plot(epochs, training_accuracies, marker="o", label="Training accuracy")
    accuracy_axis.plot(epochs, validation_accuracies, marker="o", label="Validation accuracy")
    accuracy_axis.set_title("Training and Validation Accuracy")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy (%)")
    accuracy_axis.set_xticks(epochs)
    accuracy_axis.grid(True, alpha=0.3)
    accuracy_axis.legend()

    loss_axis.plot(epochs, training_losses, marker="o", label="Training loss")
    loss_axis.plot(epochs, validation_losses, marker="o", label="Validation loss")
    loss_axis.set_title("Training and Validation Loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Loss")
    loss_axis.set_xticks(epochs)
    loss_axis.grid(True, alpha=0.3)
    loss_axis.legend()

    figure.tight_layout()

    if output_path is not None:
        save_path = Path(output_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=150)
        print(f"Saved training curves to {save_path}")

    if show:
        plt.show()
    else:
        plt.close(figure)
