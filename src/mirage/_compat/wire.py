"""Compatibility import for mirage.storage.wire."""

import sys

from mirage.storage import wire

sys.modules[__name__] = wire
