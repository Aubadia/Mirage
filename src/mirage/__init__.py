"""Mirage's installed command. Scheduler imports never initialize PyTorch."""

from __future__ import annotations

import sys
from pathlib import Path

# Search the legacy import shims only after the current package modules.
# Loading them on demand keeps the controller independent of PyTorch.
__path__.append(str(Path(__file__).parent / "_compat"))


def main() -> None:
    """Show help when called without a command, including programmatic smoke checks."""
    from mirage.cli import dispatch

    args = sys.argv[1:] if Path(sys.argv[0]).stem == "mirage" else []
    code = dispatch(args)
    if code:
        raise SystemExit(code)
