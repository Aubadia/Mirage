"""Compatibility import for mirage.cluster.campaign."""

import sys

from mirage.cluster import campaign

sys.modules[__name__] = campaign
