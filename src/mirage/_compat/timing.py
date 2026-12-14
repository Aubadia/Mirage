"""Compatibility import for mirage.cluster.timing."""

import sys

from mirage.cluster import timing

sys.modules[__name__] = timing
