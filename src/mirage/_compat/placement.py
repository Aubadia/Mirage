"""Compatibility import for mirage.cluster.placement."""

import sys

from mirage.cluster import placement

sys.modules[__name__] = placement
