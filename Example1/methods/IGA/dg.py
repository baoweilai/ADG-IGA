"""Solve one fixed-patch SIPDG grid from the common initial physical cells."""

import argparse
import json
from pathlib import Path
import pickle
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import study

study.numerical_paths()
import numpy as np
from atom_adaptive.configuration.model import build_atom_config
from IGA.assembly import assemble
from IGA.mesh import expand_solution, free_spaces
from IGA.solver import solve
from IGA.uniform import make_patches

def main():
    """Solve with TB-DG preconditioning."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, choices=study.DEGREES, required=True)
    parser.add_argument("--level", type=int, choices=study.FIXED_DG_LEVELS, required=True)
    parser.add_argument("--output", type=Path, default=study.RESULT_ROOT / "dg")
    args = parser.parse_args()
    target = args.output / f"p{args.degree}" / f"q{args.level:02}"
    target.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = build_atom_config(args.degree)
    patches = make_patches(args.degree, args.level)
    spaces = free_spaces(patches, config.domain)
    operators = assemble(spaces, config)
    initial = np.ones((operators.mass.shape[0], 1))
    vector, eigenvalue = solve("dg_iga", operators, initial, config)
    elapsed = perf_counter() - started
    solution = expand_solution(patches, spaces, vector)
    with (target / "field.pkl").open("wb") as stream:
        pickle.dump(solution, stream, protocol=pickle.HIGHEST_PROTOCOL)
    record = {
        'eigenvalue': eigenvalue,
        'degree': args.degree,
        'level': args.level,
        'dofs': operators.mass.shape[0],
        'patches': len(patches),
        'compute_seconds': elapsed,
    }
    (target / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(json.dumps(record), flush=True)

if __name__ == "__main__":
    main()
