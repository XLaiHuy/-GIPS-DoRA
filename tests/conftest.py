"""Pytest configuration and fixture setup."""

import sys
from pathlib import Path

# Ensure workspace root is always at the head of sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
