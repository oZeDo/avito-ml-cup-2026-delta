"""Module entry point for ``python -m ranker_core``."""

from __future__ import annotations

import sys

from ranker_core.cli import main

if __name__ == "__main__":
    sys.exit(main())
