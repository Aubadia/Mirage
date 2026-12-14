"""Compatibility import for mirage.centaur.corpus."""

import sys

from mirage.centaur import corpus

sys.modules[__name__] = corpus
