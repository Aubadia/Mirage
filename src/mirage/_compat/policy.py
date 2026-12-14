"""Compatibility import for mirage.mutation.policy."""

import sys

from mirage.mutation import policy

sys.modules[__name__] = policy
