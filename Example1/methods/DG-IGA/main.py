"""Run one adaptive degree with multiplicity-scaled IETI-DP."""

import argparse
from pathlib import Path

import bootstrap
import study
from run import calculate

def main():
    "Run to the configured adaptive level."

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, choices=study.DEGREES, required=True)
    parser.add_argument("--output", type=Path, default=study.RESULT_ROOT / "ieti")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    calculate(args.degree, study.IETI_LEVELS[args.degree], args.output)

if __name__ == "__main__":
    main()
