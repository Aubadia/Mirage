"""Compatibility import for mirage.mutation.engine."""

import sys

from mirage.mutation import engine

sys.modules[__name__] = engine
