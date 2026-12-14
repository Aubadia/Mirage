"""Compatibility import for mirage.cluster.scheduler."""

import sys

from mirage.cluster import scheduler

sys.modules[__name__] = scheduler
