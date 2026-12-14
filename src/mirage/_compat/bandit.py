"""Compatibility import for mirage.mutation.bandit."""

import sys

from mirage.mutation import bandit

sys.modules[__name__] = bandit
