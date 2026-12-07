"Load the methane plot tables and sampled field."

import numpy as np
from scipy.io import loadmat

from iga_common.results import read_history

STAGES = (
    ("Assembly", "assembly_seconds"),
    ("Solve", "solve_seconds"),
    ("Estimate", "estimate_seconds"),
    ("Mark", "mark_seconds"),
    ("Refine", "refine_seconds"),
)

def values(rows, field):
    return np.asarray([float(row[field]) for row in rows], dtype=np.float64)

def degree_rows(rows, degree):
    return sorted((row for row in rows if int(row["p"]) == degree), key=lambda row: int(row["Q"]))

class Study:
    """Read the scalar data and density samples."""

    def __init__(self, root):
        self.root = root
        self.convergence = read_history(root / "convergence.csv", encoding="utf-8-sig")
        self.theta = read_history(root / "theta_comparison.csv", encoding="utf-8-sig")
        self.timing = read_history(root / "timing.csv", encoding="utf-8-sig")
        self.field = loadmat(root / "visualization" / "reference.mat", simplify_cells=True)
        self.density_axes = [np.asarray(self.field[key]).reshape(-1) for key in ("x", "y", "z")]

    @staticmethod
    def case_rows(rows, case):
        return sorted((row for row in rows if row["case"] == case), key=lambda row: int(row["Q"]))
