"""Measure sign-aligned broken H1 errors against the finite reference."""

from pathlib import Path
import pickle

import numpy as np

from IGA.errors import volume_integrals

def load_field(path):
    """Read a saved coefficient field."""

    with Path(path).open("rb") as stream:
        return pickle.load(stream)

def paper_error(solution, reference):
    """Integrate the L2 and broken-gradient error components."""
    volume = volume_integrals(solution, reference)
    choice = 0 if volume[2] >= 0 else 1
    l2_squared = float(volume[3 + choice])
    gradient = float(volume[5 + choice])
    return {
        "dg_error": float(np.sqrt(l2_squared + gradient)),
        "l2_error": float(np.sqrt(l2_squared)),
        "gradient_error": float(np.sqrt(gradient)),
    }
