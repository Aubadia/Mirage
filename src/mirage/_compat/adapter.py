"""Compatibility import for mirage.centaur.adapter."""

import sys

from mirage.centaur import adapter

sys.modules[__name__] = adapter
