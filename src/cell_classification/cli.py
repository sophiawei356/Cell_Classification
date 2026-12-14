"""Command-line interface for training and sliding-window inference."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from cell_classification.config import CROP_SIZE, DEFAULT_STRIDE, TrainingConfig


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """Register shared training CLI flags on a subcommand parser."""
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to local dataset directory with data.csv and images/. "
        "Downloads from KaggleHub if omitted.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Maximum number of training epochs (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Mini-batch size (default: 8).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader workers (default: 0).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Adam learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early-stopping patience in consecutive validation-accuracy drops (default: 3).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split fraction (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the stratified train/validation split (default: 42).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("vit_swin_cells_classifier.pth"),
        help="Path to save the best model checkpoint (default: vit_swin_cells_classifier.pth).",
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("training_curves.png"),
        help="Path to save training/validation curves plot (default: training_curves.png).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable saving the training curves plot.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the training curves figure interactively.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize ViT and Swin without pretrained ImageNet weights.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cell-classify",
        description="ViT-B/16 + Swin-T cell classification with sliding-window inference.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train",
        help="Train the ViT+Swin model and save the best checkpoint.",
    )
    _add_training_arguments(train_parser)

    infer_parser = subparsers.add_parser(
        "infer",
        help="Run sliding-window inference on a full-size cell image.",
    )
    infer_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("vit_swin_cells_classifier.pth"),
        help="Path to a trained model checkpoint (default: vit_swin_cells_classifier.pth).",
    )
    infer_parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the full-size cell image to classify.",
    )
    infer_parser.add_argument(
        "--window-size",
        type=int,
        default=CROP_SIZE,
        help=f"Sliding-window size in pixels (default: {CROP_SIZE}).",
    )
    infer_parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=f"Sliding-window stride in pixels (default: {DEFAULT_STRIDE}).",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Train the model, reload the best checkpoint, and run sliding-window inference.",
    )
    _add_training_arguments(run_parser)
    run_parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Image to classify after training (defaults to <dataset>/images/5.png).",
    )
    run_parser.add_argument(
        "--window-size",
        type=int,
        default=CROP_SIZE,
        help=f"Sliding-window size in pixels (default: {CROP_SIZE}).",
    )
    run_parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=f"Sliding-window stride in pixels (default: {DEFAULT_STRIDE}).",
    )

    return parser


def _config_from_args(args: argparse.Namespace) -> TrainingConfig:
    """Convert parsed CLI arguments into a ``TrainingConfig``."""
    return TrainingConfig(
        data_dir=args.data_dir,
        test_size=args.test_size,
        random_state=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        early_stopping_patience=args.patience,
        model_path=args.model_path,
        plot_path=None if args.no_plot else args.plot_path,
        show_plot=args.show_plot,
        window_size=getattr(args, "window_size", CROP_SIZE),
        stride=getattr(args, "stride", DEFAULT_STRIDE),
        pretrained=not args.no_pretrained,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entrypoint for the ``cell-classify`` command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        from cell_classification.train import run_training

        run_training(_config_from_args(args))
        return 0

    if args.command == "infer":
        from cell_classification.inference import (
            inference_sliding_window,
            load_model_from_checkpoint,
        )

        model, class_names, device, _ = load_model_from_checkpoint(args.checkpoint)
        inference_sliding_window(
            model=model,
            img_path=args.image,
            class_names=class_names,
            device=device,
            window_size=args.window_size,
            stride=args.stride,
        )
        return 0

    if args.command == "run":
        from cell_classification.inference import inference_sliding_window
        from cell_classification.train import run_training

        result = run_training(_config_from_args(args))
        sample_image_path = args.image if args.image is not None else result.image_dir / "5.png"
        inference_sliding_window(
            model=result.model,
            img_path=sample_image_path,
            class_names=result.class_names,
            device=result.device,
            window_size=args.window_size,
            stride=args.stride,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
