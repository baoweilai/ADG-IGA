"""Solve Example 1 and compute its errors."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent))

from Example1.scripts.paper import solve_degree, summarize
from atom_adaptive.configuration.model import MAIN_ITERATIONS_BY_DEGREE

CASES = dict(MAIN_ITERATIONS_BY_DEGREE)
RESULTS = ROOT / "result"

def main():
    "Run the polynomial degrees and use p=5 Q11 as the finite reference."

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "solve", "postprocess", "plot"), default="all")
    parser.add_argument("--degree", type=int, choices=tuple(CASES))
    args = parser.parse_args()
    if args.degree is not None:
        if args.stage in ("postprocess", "plot"):
            parser.error("--degree selects a single solve")
        solve_degree(args.degree, CASES[args.degree], RESULTS)
        return
    if args.stage in ("all", "solve"):
        for degree in CASES:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(Path(__file__).resolve()),
                    "--degree",
                    str(degree),
                ],
                check=True,
            )
    if args.stage in ("all", "postprocess"):
        summarize(RESULTS)
    if args.stage in ("all", "plot"):
        subprocess.run([sys.executable, "-B", str(ROOT / "figures.py"), "--group", "convergence"], check=True)

if __name__ == "__main__":
    main()
