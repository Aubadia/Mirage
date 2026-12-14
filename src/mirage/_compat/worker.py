"""Compatibility import for mirage.cluster.worker."""

import sys

from mirage.cluster import worker

sys.modules[__name__] = worker
