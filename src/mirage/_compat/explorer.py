"""Compatibility import for mirage.mutation.explorer."""

import sys

from mirage.mutation import explorer

sys.modules[__name__] = explorer
