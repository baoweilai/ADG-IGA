"""Run the five comparison methods from the common initial physical grid."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

METHODS = ("iga", "adg", "ieti", "thb", "dg")

def commands(method, study):
    """Keep every IGA grid and every adaptive degree in its own process."""

    python = [sys.executable, "-u", "-B", "-X", "utf8"]
    if method in ("iga", "dg"):
        entry = "main.py" if method == "iga" else "dg.py"
        command = python + [str(study.ROOT / "IGA" / entry)]
        return [
            command + ["--degree", str(p), "--level", str(q)]
            for p in study.DEGREES
            for q in (study.IGA_LEVELS[p] if method == "iga" else study.FIXED_DG_LEVELS)
        ]
    if method == "thb":
        return [python + ["-m", "thb_iga_optimized.main"]]
    folder = "DG-IGA-ADG" if method == "adg" else "DG-IGA"
    command = python + [str(study.ROOT / folder / "main.py")]
    return [command + ["--degree", str(p)] for p in study.DEGREES]

def main():
    """Run the prescribed comparison sequence from Q1."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parent / os.environ.get("EXAMPLE2_STUDY", "study.json")
    )
    parser.add_argument("--method", choices=METHODS, nargs="+")
    args = parser.parse_args()
    os.environ["EXAMPLE2_STUDY"] = str(args.config.resolve())
    import study

    selected = tuple(args.method) if args.method else METHODS
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(study.ADG / "src"), str(study.ROOT)))
    for method in selected:
        for command in commands(method, study):
            subprocess.run(command, cwd=study.ROOT, env=environment, check=True)

if __name__ == "__main__":
    main()
