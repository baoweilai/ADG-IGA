"""Solve the adaptive atom problem with IETI-DP."""

import gc
import json
import pickle
from time import perf_counter

import bootstrap
import numpy as np
from scipy.sparse.linalg import lobpcg
from threadpoolctl import threadpool_limits

from IGA.mesh import apply_axis
from estimator import indicators, mark
from ieti import IETI
from mesh import axis_knots, initial_mesh, restriction, split_mesh
from operators import assemble, configuration, field

THETA = 0.8
DISPARITY = 5

def transfer(previous, operators):
    """Represent the previous continuous field exactly by tensor knot insertion."""

    source = {p.uid: p for p in previous["patches"]}
    local = np.empty(operators.basis.shape[0])
    for space in operators.spaces:
        patch = space.patch
        parent = source[patch.uid] if patch.uid in source else source[patch.parent_uid]
        values = previous["orbitals"][parent.full_dofs, 0].reshape(tuple(parent.dof_shape), order="F")
        if parent.uid != patch.uid:
            for axis in range(3):
                matrix = restriction(axis_knots(parent, axis), axis_knots(patch, axis), patch.degree)
                values = apply_axis(matrix, values, axis)
        ids = space.full_ids - patch.full_dofs[0]
        local[space.offset : space.offset + space.size] = values.ravel(order="F")[ids]
    vector = local[operators.masters]
    return vector[:, None]

def calculate(degree, levels, output):
    """Save fields and running times for the adaptive levels."""

    directory = output / f"p{degree}"
    directory.mkdir(parents=True, exist_ok=True)
    config = configuration(degree)
    mesh_started = perf_counter()
    patches = initial_mesh(degree)
    initial_mesh_seconds = perf_counter() - mesh_started
    records = []
    previous = None
    cumulative = 0.0
    with threadpool_limits(1):
        for level in range(1, levels + 1):
            started = perf_counter()
            operators = assemble(patches, config)
            initial = np.ones((operators.basis.shape[1], 1)) if previous is None else transfer(previous, operators)
            preconditioner = IETI(operators)
            values, vectors, residuals = lobpcg(
                operators.hamiltonian,
                initial,
                B=operators.mass,
                M=preconditioner,
                largest=False,
                tol=config.eigensolver_tolerance,
                maxiter=config.eigensolver_max_iterations,
                retResidualNormsHistory=True,
            )
            eigenvalue = float(values[0])
            native = float(np.linalg.norm(operators.hamiltonian @ vectors - eigenvalue * (operators.mass @ vectors)))
            if native >= config.eigensolver_tolerance:
                raise ArithmeticError(f"LOBPCG did not attain its native tolerance: {native:.3e}")
            solution = field(operators, vectors)
            squared, _, _ = indicators(solution, eigenvalue, config, operators.topology)
            estimator = float(np.sqrt(squared.sum()))
            marked = mark(squared, THETA)
            next_patches, _ = split_mesh(patches, marked, DISPARITY, operators.topology)
            mesh_seconds = initial_mesh_seconds if level == 1 else 0.0
            elapsed = perf_counter() - started + mesh_seconds
            cumulative += elapsed
            record = {
                'degree': degree,
                'level': level,
                'patches': len(patches),
                'dofs': operators.basis.shape[1],
                'eigenvalue': eigenvalue,
                'lobpcg_iterations': max(0, len(residuals) - 3),
                'estimator': estimator,
                'compute_seconds': elapsed,
                'cumulative_compute_seconds': cumulative,
            }
            records.append(record)
            with (directory / f"q{level:02}.pkl").open("wb") as stream:
                pickle.dump(solution, stream, protocol=pickle.HIGHEST_PROTOCOL)
            (directory / "results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf8")
            print(
                f"p={degree} Q={level}: N={record['dofs']} lambda={eigenvalue:.14f} "
                f"eta={estimator:.5e} time={elapsed:.2f}s cumulative={cumulative:.2f}s",
                flush=True,
            )
            previous = solution
            patches = next_patches
            del preconditioner, operators
            gc.collect()
    return records
