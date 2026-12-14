"""Compatibility import for mirage.cluster.environment."""

import sys

from mirage.cluster import environment

sys.modules[__name__] = environment
