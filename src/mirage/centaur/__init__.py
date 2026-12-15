"""Centaur corpus, execution, adapter and replay."""

from pathlib import Path

# Worker setup and the torch-free controller must agree before importing Centaur.
CENTAUR_REVISION = Path(__file__).with_name("REVISION").read_text("ascii").strip()
DEFAULT_INPUTS = Path(".tmp/fuzz_inputs")
