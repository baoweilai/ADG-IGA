"""Run p=1 through p=5 serially and retain scalar results and occupied fields."""

import csv
import pickle

import numpy as np

from atom_adaptive.configuration.model import REFERENCE_ITERATION
from Example1.scripts import workflow as driver
from Example1.scripts.dg_reference import face_tree, reference_error, volume_tree

DEGREES = (1, 2, 3, 4, 5)
TIME_COLUMNS = (
    "quadrature_seconds", "static_seconds", "projection_seconds", "solver_seconds", "estimator_seconds",
    "marking_seconds", "refinement_seconds",
)

def load_solution(path):
    """Read one saved occupied coefficient field from this calculation."""

    with path.open("rb") as stream:
        return pickle.load(stream)

def solve_degree(degree, levels, output):
    """Run one polynomial degree and save its fields."""
    driver.run(degree, levels, output / f"p{degree}", output / "fields")

def summarize(output):
    "Compute reference errors at the selected levels."

    rows = []
    reference_level = REFERENCE_ITERATION
    for degree in DEGREES:
        with (output / f"p{degree}" / "history.csv").open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        rows.extend(records)
        if degree == 5:
            final_reference = records[-1]
    reference_energy = float(final_reference["eigenvalue"])
    reference = load_solution(output / "fields" / f"p5_q{reference_level}.pkl")
    config = driver.example_config(5)
    mesh = driver.initial_mesh(config)
    grid = np.unique(np.concatenate([p.nodes[0] for p in mesh]))
    prepared = (volume_tree(reference, grid), face_tree(reference, grid, config.penalty_constant))
    points = []
    cumulative = {degree: 0.0 for degree in DEGREES}
    for record in rows:
        degree, level = int(record["degree"]), int(record["level"])
        solution = load_solution(output / "fields" / f"p{degree}_q{level}.pkl")
        errors = reference_error(solution, reference, grid, config.penalty_constant, prepared)
        value = float(record["eigenvalue"])
        cumulative[degree] += sum(float(record[field]) for field in TIME_COLUMNS)
        point = {
            "is_reference": degree == 5 and level == reference_level,
            "time_cumulative_s": cumulative[degree],
            'l2_error': errors['l2_error'],
            'gradient_error': errors['gradient_error'],
            'penalty_error': errors['penalty_error'],
            'degree': degree,
            'level': level,
            'dofs': int(record['dofs']),
            'eigenvalue': value,
            'energy_error': abs(value - reference_energy),
            'estimator': float(record['estimator']),
            "dg_error": errors["dg_error"],
        }
        points.append(point)
    driver.write_history(output / "points.csv", points)
