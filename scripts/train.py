#!/usr/bin/env python3
"""Training entry point.

  python scripts/train.py --version drift_gen --ckpt-dir ckpts/gen --run-name gen
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.common.trainer import main

if __name__ == "__main__":
    main()
