"""Compatibility import for mirage.oracle.comparison."""

import sys

from mirage.oracle import comparison

sys.modules[__name__] = comparison
