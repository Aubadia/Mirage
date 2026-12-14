"""Compatibility import for mirage.mutation.transformations."""

import sys

from mirage.mutation import transformations

sys.modules[__name__] = transformations
