"""Ensure the local `python/` and `apps/` dirs are importable during tests.

hw3/hw4 test files import `needle` and app modules without appending to
sys.path themselves (the course runs pytest with the package dir on
PYTHONPATH). This conftest makes `python -m pytest` work from the hw root.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
for sub in ("python", "apps"):
    p = os.path.join(_here, sub)
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
