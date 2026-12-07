"Load the LiH plot tables."

import numpy as np

from iga_common.results import read_history

STAGES = (
    ("Assembly", "assembly_seconds"),
    ("Solve", "solve_seconds"),
    ("Estimate", "estimate_seconds"),
    ("Mark", "mark_seconds"),
    ("Refine", "refine_seconds"),
)

def values(rows, key):
    return np.asarray([float(row[key]) for row in rows], dtype=np.float64)

def degree_rows(rows, degree):
    return sorted((r for r in rows if int(r["p"]) == degree), key=lambda r: int(r["Q"]))

class Study:
    """Read the scalar data for the molecular figures."""

    def __init__(self, root):
        self.root = root
        self.convergence = read_history(root / "convergence.csv")
        self.timing = read_history(root / "timing.csv")
        self.bond = read_history(root / "energy_bond.csv")
