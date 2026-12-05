"""Portable source-checkout launcher (also works without an editable install)."""

import sys
from pathlib import Path
from dotenv import load_dotenv

root = Path(__file__).resolve().parent
load_dotenv(root / ".env.local", override=False, interpolate=False)
sys.path.insert(0, str(root / "src"))

from orbitforge.__main__ import main

if __name__ == "__main__":
    main()
