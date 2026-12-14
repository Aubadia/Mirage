"""Compatibility import for mirage.cluster.pilot."""

import sys

from mirage.cluster import pilot

sys.modules[__name__] = pilot
