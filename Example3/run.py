"""Run the methane polynomial-degree convergence study."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from iga_common.study import run_degrees
from Example3.scripts.run_paper import cases, compute

RESULTS = ROOT / "result"
DEGREES = (1, 2, 3, 5)
ROOTS = {p: RESULTS / "calculations" / f"p{p}_theta3" for p in DEGREES}

def run_case(degree):
    """Compute one degree with its configured adaptive endpoint."""
    config = cases()[f"p{degree}_theta3"]
    compute(ROOTS[degree], config)

if __name__ == "__main__":
    run_degrees(__file__, run_case, DEGREES)
