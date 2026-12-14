"""Mirage's installed command. Scheduler imports never initialize PyTorch."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    """Show help when called without a command, including programmatic smoke checks."""
    from .cli import dispatch

    args = sys.argv[1:] if Path(sys.argv[0]).stem == "mirage" else []
    code = dispatch(args)
    if code:
        raise SystemExit(code)
