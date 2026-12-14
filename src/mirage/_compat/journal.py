"""Compatibility import for mirage.storage.journal."""

import sys

from mirage.storage import journal

sys.modules[__name__] = journal
