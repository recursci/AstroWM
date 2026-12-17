"""python -m metrics.stage2 --task t1|t3|t5 --pred FILE --out DIR (also executable by its file path)."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from metrics.stage2.score import main

if __name__ == "__main__":
    raise SystemExit(main())
