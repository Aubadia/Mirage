"""Compatibility import for mirage.mutation.groups."""

import sys

from mirage.mutation import groups

sys.modules[__name__] = groups
