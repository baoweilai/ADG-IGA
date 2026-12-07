"Run the molecular calculation serially."

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Example3.scripts.run_paper import DEGREES, PROJECT, cases

def stages():
    """List each required calculation and aggregation in execution order."""

    tasks = [("main", index) for index in range(len(cases()))]
    tasks += [("errors", index) for index in range(len(DEGREES))]
    tasks += [("visualization", 0), ("finish-main", 0)]
    return tasks

def main():
    """Execute one child at a time and release its memory before the next case."""

    for stage, index in stages():
        command = [sys.executable, "-u", "-B", str(PROJECT / "scripts" / "run_paper.py"), stage]
        if index:
            command += ["--index", str(index)]
        subprocess.run(command, cwd=PROJECT, check=True)

if __name__ == "__main__":
    main()
