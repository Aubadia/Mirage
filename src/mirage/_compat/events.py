"""Compatibility import for mirage.storage.events."""

import sys

from mirage.storage import events

sys.modules[__name__] = events
