"""Unit tests for the cell_classification package."""

import ast
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import _config_from_args, build_parser
from src.config import (
    CROP_SIZE,
    DATASET_HANDLE,
    DEFAULT_STRIDE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrainingConfig,
)
from src.inference import _window_starts, compute_window_starts


class PackageStructureTests(unittest.TestCase):
    """Verify syntax, docstrings, and core architecture across all package modules."""

    def test_all_python_modules_parse_cleanly(self):
        py_files = sorted(PKG_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for py_file in py_files:
            with self.subTest(module=py_file.name):
                ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    def test_every_function_and_method_has_a_docstring(self):
        for py_file in sorted(PKG_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    with self.subTest(target=f"{py_file.name}:{node.name}"):
                        self.assertIsNotNone(ast.get_docstring(node))
                elif isinstance(node, ast.ClassDef):
                    with self.subTest(target=f"{py_file.name}:{node.name}"):
                        self.assertIsNotNone(ast.get_docstring(node))
                    for member in node.body:
                        if isinstance(member, ast.FunctionDef):
                            with self.subTest(
                                target=f"{py_file.name}:{node.name}.{member.name}"
                            ):
                                self.assertIsNotNone(ast.get_docstring(member))

    def test_transforms_do_not_use_resize(self):
        data_source = (PKG_DIR / "data.py").read_text(encoding="utf-8")
        self.assertIn("T.RandomCrop", data_source)
        self.assertIn("T.CenterCrop", data_source)
        self.assertIn("T.RandomHorizontalFlip()", data_source)
        self.assertNotIn("T.Resize", data_source)

    def test_model_uses_vit_b16_and_swin_t_concatenation(self):
        model_source = (PKG_DIR / "model.py").read_text(encoding="utf-8")
        for required in (
            "models.vit_b_16",
            "models.swin_t",
            "ViT_B_16_Weights.DEFAULT",
            "Swin_T_Weights.DEFAULT",
            "nn.Identity()",
            "torch.cat",
            "nn.Linear",
        ):
            with self.subTest(required=required):
                self.assertIn(required, model_source)

    def test_training_early_stopping_and_best_checkpoint_reload(self):
        train_source = (PKG_DIR / "train.py").read_text(encoding="utf-8")
        for required in (
            "best_validation_accuracy",
            "previous_validation_accuracy",
            "consecutive_accuracy_drops",
            "validation_accuracy >= best_validation_accuracy",
            "validation_accuracy < previous_validation_accuracy",
            "torch.save",
            "torch.load",
            "model.load_state_dict",
        ):
            with self.subTest(required=required):
                self.assertIn(required, train_source)

    def test_visualization_plots_accuracy_and_loss(self):
        viz_source = (PKG_DIR / "visualization.py").read_text(encoding="utf-8")
        for required in (
            "plt.subplots(1, 2, figsize=(12, 4))",
            'label="Training accuracy"',
            'label="Validation accuracy"',
            'label="Training loss"',
            'label="Validation loss"',
            'set_ylabel("Accuracy (%)")',
            'set_ylabel("Loss")',
        ):
            with self.subTest(required=required):
                self.assertIn(required, viz_source)


class ConfigTests(unittest.TestCase):
    """Verify default configuration constants and TrainingConfig values."""

    def test_default_constants_and_training_config(self):
        self.assertEqual(DATASET_HANDLE, "mohammad2012191/cells-types")
        self.assertEqual(IMAGENET_MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(IMAGENET_STD, (0.229, 0.224, 0.225))
        self.assertEqual(CROP_SIZE, 224)
        self.assertEqual(DEFAULT_STRIDE, 112)

        cfg = TrainingConfig()
        self.assertIsNone(cfg.data_dir)
        self.assertEqual(cfg.test_size, 0.2)
        self.assertEqual(cfg.random_state, 42)
        self.assertEqual(cfg.batch_size, 8)
        self.assertEqual(cfg.num_workers, 0)
        self.assertEqual(cfg.learning_rate, 1e-4)
        self.assertEqual(cfg.num_epochs, 5)
        self.assertEqual(cfg.early_stopping_patience, 3)
        self.assertEqual(cfg.model_path, Path("vit_swin_cells_classifier.pth"))
        self.assertEqual(cfg.window_size, 224)
        self.assertEqual(cfg.stride, 112)
        self.assertTrue(cfg.pretrained)


class SlidingWindowGeometryTests(unittest.TestCase):
    """Verify sliding-window coordinate calculation covers full image dimensions."""

    def test_window_starts_cover_edges(self):
        self.assertEqual(_window_starts(704, 224, 112), [0, 112, 224, 336, 448, 480])
        self.assertEqual(_window_starts(520, 224, 112), [0, 112, 224, 296])
        self.assertEqual(_window_starts(224, 224, 112), [0])
        self.assertEqual(compute_window_starts(336, 224, 112), [0, 112])

    def test_window_starts_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            _window_starts(200, 224, 112)
        with self.assertRaises(ValueError):
            _window_starts(500, 0, 112)
        with self.assertRaises(ValueError):
            _window_starts(500, 224, 0)


class CLITests(unittest.TestCase):
    """Verify CLI argument parsing for train, infer, and run subcommands."""

    def test_train_subcommand_defaults_and_overrides(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "train",
                "--data-dir",
                "/tmp/cells",
                "--epochs",
                "10",
                "--batch-size",
                "16",
                "--no-plot",
                "--no-pretrained",
            ]
        )
        cfg = _config_from_args(args)
        self.assertEqual(cfg.data_dir, Path("/tmp/cells"))
        self.assertEqual(cfg.num_epochs, 10)
        self.assertEqual(cfg.batch_size, 16)
        self.assertIsNone(cfg.plot_path)
        self.assertFalse(cfg.pretrained)

    def test_infer_subcommand_parsing(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "infer",
                "--checkpoint",
                "best.pth",
                "--image",
                "images/5.png",
                "--window-size",
                "224",
                "--stride",
                "112",
            ]
        )
        self.assertEqual(args.command, "infer")
        self.assertEqual(args.checkpoint, Path("best.pth"))
        self.assertEqual(args.image, Path("images/5.png"))
        self.assertEqual(args.window_size, 224)
        self.assertEqual(args.stride, 112)

    def test_run_subcommand_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["run", "--image", "sample.png", "--show-plot"])
        self.assertEqual(args.command, "run")
        self.assertEqual(args.image, Path("sample.png"))
        cfg = _config_from_args(args)
        self.assertTrue(cfg.show_plot)


if __name__ == "__main__":
    unittest.main()
