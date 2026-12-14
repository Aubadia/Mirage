"""Compatibility import for mirage.centaur.replay."""

import sys

from mirage.centaur import replay

sys.modules[__name__] = replay
