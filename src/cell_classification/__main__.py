"""Allow running the package via ``python -m cell_classification``."""

from cell_classification.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
