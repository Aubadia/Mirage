"""Compatibility import for mirage.mutation.state."""

import sys

from mirage.mutation import state

sys.modules[__name__] = state
