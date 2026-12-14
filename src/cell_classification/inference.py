"""Sliding-window inference and checkpoint loading utilities."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from cell_classification.config import CROP_SIZE, DEFAULT_STRIDE


def _window_starts(length: int, window_size: int, stride: int) -> List[int]:
    """Calculate window positions that cover a complete image dimension.

    Args:
        length: Size of the image dimension in pixels.
        window_size: Size of each sliding window in pixels.
        stride: Number of pixels between adjacent window starts.

    Returns:
        list[int]: Ordered window-start positions including the far edge.

    Raises:
        ValueError: If ``window_size`` or ``stride`` is not positive, or if
            the image dimension is smaller than the window.
    """
    if window_size <= 0:
        raise ValueError(f"Window size must be positive, got {window_size}.")
    if stride <= 0:
        raise ValueError(f"Stride must be positive, got {stride}.")
    if length < window_size:
        raise ValueError(
            f"Image dimension {length} is smaller than window size {window_size}."
        )

    starts = list(range(0, length - window_size + 1, stride))
    final_start = length - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


compute_window_starts = _window_starts


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[Any] = None,
) -> Tuple[Any, List[str], Any, Dict[str, Any]]:
    """Restore a trained ``VitSwinConcat`` model and class metadata from disk.

    Args:
        checkpoint_path: Path to the saved ``.pth`` checkpoint.
        device: Optional compute device; defaults to the best available device.

    Returns:
        tuple: ``(model, class_names, device, checkpoint)``.
    """
    import torch

    from cell_classification.model import VitSwinConcat, get_device

    resolved_device = device if device is not None else get_device()
    checkpoint = torch.load(Path(checkpoint_path), map_location=resolved_device)
    class_names = list(checkpoint["class_names"])

    model = VitSwinConcat(num_classes=len(class_names), pretrained=False).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, class_names, resolved_device, checkpoint


def inference_sliding_window(
    model: Any,
    img_path: Union[str, Path],
    class_names: Sequence[str],
    device: Any,
    window_size: int = CROP_SIZE,
    stride: int = DEFAULT_STRIDE,
    verbose: bool = True,
) -> Tuple[str, Dict[str, float]]:
    """Classify a full image by averaging overlapping patch predictions.

    Args:
        model: Trained image-classification model.
        img_path: Path to the full-size image.
        class_names: Ordered class names corresponding to model output indices.
        device: Compute device on which to run inference.
        window_size: Width and height of each square patch in pixels.
        stride: Number of pixels between adjacent patch positions.
        verbose: Whether to print per-patch probabilities, average, and final class.

    Returns:
        tuple: Predicted class name and averaged class-probability mapping.

    Raises:
        ValueError: If either image dimension is smaller than the window.
    """
    from PIL import Image
    import torch

    from cell_classification.data import build_patch_transform

    patch_transform = build_patch_transform()

    with Image.open(img_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        x_starts = _window_starts(width, window_size, stride)
        y_starts = _window_starts(height, window_size, stride)

        patch_probabilities = []
        patch_locations = []
        model.eval()
        with torch.no_grad():
            for top in y_starts:
                for left in x_starts:
                    patch = image.crop((left, top, left + window_size, top + window_size))
                    patch_tensor = patch_transform(patch).unsqueeze(0).to(device)
                    logits = model(patch_tensor)
                    probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu()
                    patch_probabilities.append(probabilities)
                    patch_locations.append((left, top))

    average_probabilities = torch.stack(patch_probabilities).mean(dim=0)
    average_result = {
        class_name: float(average_probabilities[class_index])
        for class_index, class_name in enumerate(class_names)
    }

    if verbose:
        for patch_index, (probabilities, (left, top)) in enumerate(
            zip(patch_probabilities, patch_locations)
        ):
            patch_result = {
                class_name: float(probabilities[class_index])
                for class_index, class_name in enumerate(class_names)
            }
            print(f"Patch {patch_index} at (x={left}, y={top}): ", patch_result)
        print("Average: ", average_result)

    final_class = class_names[int(average_probabilities.argmax().item())]
    if verbose:
        print("Final class: ", final_class)

    return final_class, average_result
