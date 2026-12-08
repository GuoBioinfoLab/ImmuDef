# -*- coding: utf-8 -*-
"""Settings shared by the tests: the repository root on sys.path, and no __pycache__ in the repository."""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
