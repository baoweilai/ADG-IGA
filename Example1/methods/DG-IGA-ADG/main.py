"""Run one fresh ADG degree to its configured level at the shared tolerance."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import study

study.numerical_paths()
from workflow import run

def main():
    "Run ADG support refinement with TI-SGS preconditioning."

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, choices=study.DEGREES, required=True)
    parser.add_argument("--output", type=Path, default=study.RESULT_ROOT / "adg")
    args = parser.parse_args()
    case = args.output / f"p{args.degree}"
    levels = study.ADAPTIVE_LEVELS[args.degree]
    run(args.degree, levels, case, case / "fields")

if __name__ == "__main__":
    main()
