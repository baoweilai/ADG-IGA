"""Define the shared solver tolerance, initial grid and prescribed cases."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ADG = ROOT / "DG-IGA-ADG"
CONFIGURATION = ROOT / os.environ.get("EXAMPLE2_STUDY", "study.json")
SETTINGS = json.loads(CONFIGURATION.read_text(encoding="utf8"))
DEGREES = tuple(SETTINGS["degrees"])
ADAPTIVE_LEVELS = {int(p): q for p, q in SETTINGS["adg_levels"].items()}
IETI_LEVELS = {int(p): q for p, q in SETTINGS["ieti_levels"].items()}
IGA_LEVELS = {int(p): tuple(range(1, q + 1)) for p, q in SETTINGS["iga_levels"].items()}
FIXED_DG_LEVELS = tuple(range(1, SETTINGS["fixed_dg_levels"] + 1))
THB_CONFIG = ROOT / SETTINGS["thb_config"]
RESULT_ROOT = ROOT / SETTINGS["result_root"]
LOBPCG_TOLERANCE = SETTINGS["lobpcg_tolerance"]
LOBPCG_MAX_ITERATIONS = SETTINGS["lobpcg_max_iterations"]
INITIAL_BREAKS = tuple(SETTINGS["initial_breaks"])

def numerical_paths():
    """Resolve the comparison's numerical sources independently of the cwd."""

    sys.path[:0] = [str(ADG / "src"), str(ADG), str(ROOT)]
