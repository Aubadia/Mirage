"""Compatibility import for mirage.mutation.registry."""

import sys

from mirage.mutation import registry

sys.modules[__name__] = registry
