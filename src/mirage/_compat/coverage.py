"""Compatibility import for mirage.mutation.coverage."""

import sys

from mirage.mutation import coverage

sys.modules[__name__] = coverage
