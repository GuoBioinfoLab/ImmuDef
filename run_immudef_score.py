# -*- coding: utf-8 -*-
"""Entry point: python run_immudef_score.py --input <count table> [options]   (see README.md)."""
import os
import sys

sys.dont_write_bytecode = True                       # no __pycache__ in the repository
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from immudef.cli import main                        # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
