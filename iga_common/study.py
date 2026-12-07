"""Run the prescribed degrees as independent local calculations."""

import argparse
from pathlib import Path
import subprocess
import sys

def run_degrees(entry, run_case, degrees=(1, 2, 3, 4, 5)):
    """Run one degree or the complete configured degree sequence."""
    entry = Path(entry).resolve()
    parser = argparse.ArgumentParser(description="Run the polynomial-degree study.")
    parser.add_argument("--degree", type=int, choices=degrees)
    args = parser.parse_args()
    if args.degree is not None:
        run_case(args.degree)
        return False
    for degree in degrees:
        subprocess.run(
            [sys.executable, "-u", "-B", str(entry), "--degree", str(degree)],
            cwd=entry.parent, check=True,
        )
    return True
