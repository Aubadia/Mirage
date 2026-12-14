"""Compatibility import for mirage.centaur.execution."""

import sys

from mirage.centaur import execution

sys.modules[__name__] = execution
