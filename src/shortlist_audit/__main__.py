"""Allow running the CLI via `python -m shortlist_audit`."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
