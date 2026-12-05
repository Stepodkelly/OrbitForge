"""Portable source-checkout launcher (also works without an editable install)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from orbitforge.__main__ import main

if __name__ == "__main__":
    main()
