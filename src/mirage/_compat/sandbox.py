"""Compatibility import for mirage.cluster.sandbox."""

import sys

from mirage.cluster import sandbox

sys.modules[__name__] = sandbox
