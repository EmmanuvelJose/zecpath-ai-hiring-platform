"""pytest configuration: the project root on sys.path, so tests import the packages (parsers, utils, ...)."""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
