"""Load the existing single-atom quadrature and tensor assembly modules."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
COMPARE = ROOT.parent
ATOM = COMPARE / "DG-IGA-ADG"
sys.path[:0] = [str(ATOM / "src"), str(ATOM), str(COMPARE)]
