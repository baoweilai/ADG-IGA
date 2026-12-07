"""Solve the adaptive three-dimensional THB-IGA Coulomb eigenproblem."""

import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import time
import study

def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.RESULT_ROOT / "thb")
    parser.add_argument("--degree", type=int, choices=study.DEGREES)
    return parser.parse_args()

CSV_FIELDS = ("p", "iter", "Ndof", "time_cumulative_s")

def atomic_pickle(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=5)
    os.replace(temporary, path)

def atomic_csv(path, records):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)

def mark_functions(indicators, theta, np):
    # Break indicator ties by basis index and select the shortest Dörfler prefix.
    order = np.lexsort((np.arange(len(indicators)), -indicators))
    total = float(indicators.sum())
    if total <= 0.0:
        raise RuntimeError("Zero residual indicator cannot drive another refinement.")
    count = int(np.searchsorted(np.cumsum(indicators[order]), theta * total)) + 1
    return order[:count]

def solve_system(K, V, M, initial, config, np, lobpcg, LinearOperator, cholesky):
    A = (K + V).tocsr()
    P = (K + config["elliptic_shift"] * M).tocsc()
    scaling = 1.0 / np.sqrt(P.diagonal())
    scaled = P.multiply(scaling[:, None]).multiply(scaling[None, :]).tocsc()
    scaled.indices = scaled.indices.astype(np.int64, copy=False)
    scaled.indptr = scaled.indptr.astype(np.int64, copy=False)
    factor = cholesky(scaled, ordering_method=config["ordering"], use_long=True)

    def apply(rhs):
        column = np.asarray(rhs).reshape(len(scaling), -1)
        result = scaling[:, None] * factor(scaling[:, None] * column)
        return result[:, 0] if np.asarray(rhs).ndim == 1 else result

    preconditioner = LinearOperator(A.shape, matvec=apply, matmat=apply, dtype=np.float64)
    initial = initial / np.sqrt(initial @ (M @ initial))
    _, vectors = lobpcg(
        A,
        initial[:, None],
        B=M,
        M=preconditioner,
        tol=config["lobpcg_tolerance"],
        maxiter=config["lobpcg_max_iterations"],
        largest=False,
    )
    vector = vectors[:, 0]
    vector /= np.sqrt(vector @ (M @ vector))
    eigenvalue = float(vector @ (A @ vector))
    residual = float(np.linalg.norm(A @ vector - eigenvalue * (M @ vector)))
    if residual > config["eigen_tolerance"]:
        raise RuntimeError(f"LOBPCG residual: {residual:.17g}")
    return vector, eigenvalue

def run():
    args = arguments()
    config = json.loads(study.THB_CONFIG.read_text(encoding="utf-8"))
    degrees = config["degrees"] if args.degree is None else [args.degree]

    import numpy as np
    from scipy.sparse.linalg import LinearOperator, lobpcg
    from sksparse.cholmod import cholesky
    from .hierarchy import Space
    from .assembly import AssemblyBackend

    args.output.mkdir(parents=True, exist_ok=True)
    all_records = []
    for p in degrees:
        max_iter = config["iterations_by_degree"][str(p)]
        directory = args.output / f"p{p}"
        directory.mkdir(exist_ok=True)
        records = []
        backend = AssemblyBackend(config)
        phase_started = time.perf_counter()
        space = Space(p, [config["initial_breaks"]] * 3)
        initial_full = np.ones(len(space.labels))
        space_seconds = time.perf_counter() - phase_started
        for iteration in range(1, max_iter + 1):
            started = time.perf_counter()
            free = space.free_ids
            K_full, V_full, M_full = backend.assemble(space)
            K = K_full[free, :][:, free].tocsr()
            V = V_full[free, :][:, free].tocsr()
            M = M_full[free, :][:, free].tocsr()
            vector, eigenvalue = solve_system(
                K, V, M, initial_full[free], config, np, lobpcg, LinearOperator, cholesky
            )
            coefficients = np.zeros(len(space.labels))
            coefficients[free] = vector
            indicators = backend.indicators(space, coefficients, eigenvalue)
            elapsed = time.perf_counter() - started + space_seconds
            cumulative = elapsed + (records[-1]["time_cumulative_s"] if records else 0.0)
            row = dict(
                p=p,
                iter=iteration,
                Ndof=len(free),
                time_cumulative_s=cumulative,
            )
            records.append(row)
            field = {
                'configuration': config,
                'p': p,
                'iter': iteration,
                'space': space.to_dict(),
                'free_ids': free,
                'coefficients': coefficients,
                'lambda_h': eigenvalue,
            }
            atomic_pickle(directory / f"field_q{iteration:02d}.pkl", field)
            atomic_csv(directory / "results.csv", records)
            if iteration < max_iter:
                phase_started = time.perf_counter()
                marked = mark_functions(indicators, config["theta"], np)
                previous = space
                space = previous.refine(marked)
                initial_full = space.transfer_from(previous, coefficients)
                space_seconds = time.perf_counter() - phase_started
        all_records.extend(records)
    atomic_csv(args.output / "results.csv", all_records)

if __name__ == "__main__":
    run()
