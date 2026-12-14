"""Architecture and Parallel FR-4. Preserve import identity and lazy worker startup."""

import ast
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

GROUPS = {
    "mutation": "bandit coverage engine explorer groups policy registry state transformations",
    "centaur": "adapter corpus execution replay",
    "oracle": "comparison",
    "cluster": "campaign environment pilot placement sandbox scheduler timing worker",
    "storage": "events journal wire",
}


@pytest.mark.parametrize(
    ("group", "module"), [(g, m) for g, names in GROUPS.items() for m in names.split()]
)
def test_compatible_imports(group, module):
    """Both paths share the same module, hook bindings and context variables."""
    old = import_module(f"mirage.{module}")
    new = import_module(f"mirage.{group}.{module}")
    assert old is new
    assert getattr(import_module("mirage"), module) is new


def test_controller_imports():
    """The scheduler and CLI remain usable without loading torch."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, mirage.cluster.scheduler, mirage.scheduler, mirage.cli; assert mirage.cluster.scheduler is mirage.scheduler; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_worker_syntax():
    """Check nested subpackages on the Python 3.12 worker as well."""
    for path in (Path(__file__).resolve().parents[1] / "src/mirage").rglob("*.py"):
        ast.parse(path.read_text(), filename=str(path), feature_version=(3, 12))


def test_oracle_exports():
    """Architecture Oracle boundary. Both entry points use the same comparison policy."""
    oracle = import_module("mirage.oracle")
    implementation = import_module("mirage.oracle.representation")
    for attr in (
        "RepresentationOracle",
        "gradient_inputs",
        "tensor_leaves",
        "TOLERANCES",
    ):
        assert getattr(oracle, attr) is getattr(implementation, attr)
