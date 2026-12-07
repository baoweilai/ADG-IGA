"""Compare conforming THB fields with the finite reference in the broken H1 norm."""

import argparse
from collections import OrderedDict, defaultdict
import csv
from functools import lru_cache
import os
from pathlib import Path
import pickle
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_ROOT / "DG-IGA-ADG" / "src"), str(PROJECT_ROOT)]

from IGA.dg_reference import (
    DyadicTree,
    axis_factors,
    common_cells,
    field_values,
    integrate_batches,
    restriction,
    volume_tree,
)

from .hierarchy import Space
from .quadrature import axis_pattern, gauss_rule, local_spline

ERROR_FIELDS = ("p", "iter", "Ndof", "dg_error", "l2_error", "gradient_error")

def read_pickle(path):
    """Read a saved coefficient field."""

    with Path(path).open("rb") as stream:
        return pickle.load(stream)

@lru_cache(maxsize=4096)
def thb_axis_factors(key):
    """Reuse exact background-spline restrictions on one common subinterval."""

    degree, pattern, offset, width, order = key
    points, weights = gauss_rule(order)
    spline = local_spline(degree, pattern)
    coordinates = offset + width * points
    return spline(coordinates), spline(coordinates, nu=1), weights

class ReferenceEvaluator:
    """Compare THB fields against the same DG reference."""

    def __init__(self, reference_field, initial_breaks):
        reference = reference_field if isinstance(reference_field, dict) else read_pickle(reference_field)
        self.reference_degree = max(patch.degree for patch in reference["patches"])
        self.grid = np.asarray(initial_breaks, dtype=np.float64)
        self.reference = volume_tree(reference, self.grid)
        self.local_coefficients = OrderedDict()

    def _thb_tree(self, space):
        "Index the active THB leaves."

        tree = DyadicTree(self.grid, 3)
        cells = space.cells
        for start in range(0, len(cells), 4096):
            selected = cells[start : start + 4096]
            bounds = np.stack([space.cell_bounds(cell) for cell in selected])
            tree.insert_many(bounds, selected)
        return tree

    def _thb_restriction(self, space, coefficients, cell, bounds):
        """Use the cell's genuine truncated extraction in tensor evaluation."""

        if cell not in self.local_coefficients:
            rows, ids, extraction = space.cell_data(cell)
            first = rows.min(axis=0)
            tensor = np.zeros((space.p + 1,) * 3)
            local = rows - first
            tensor[local[:, 0], local[:, 1], local[:, 2]] = extraction @ coefficients[ids]
            cell_bounds = space.cell_bounds(cell)
            patterns = tuple(
                axis_pattern(space.knots[cell[0]][axis], int(first[axis]), space.p, *cell_bounds[axis])
                for axis in range(3)
            )
            self.local_coefficients[cell] = (tensor.transpose(2, 1, 0), patterns)
            space._cell_cache.pop(cell)
            if len(self.local_coefficients) > 4096:
                self.local_coefficients.popitem(last=False)
        self.local_coefficients.move_to_end(cell)
        tensor, patterns = self.local_coefficients[cell]
        cell_bounds = space.cell_bounds(cell)
        widths = np.diff(cell_bounds, axis=1).ravel()
        offsets = (bounds[:, 0] - cell_bounds[:, 0]) / widths
        fractions = np.diff(bounds, axis=1).ravel() / widths
        keys = tuple(
            (space.p, patterns[axis], float(offsets[axis]), float(fractions[axis]), self.quadrature_order)
            for axis in range(3)
        )
        return keys, tensor, widths

    def _volume_sums(self, batch, space, coefficients):
        """Accumulate both phases in serial grouped tensor contractions."""

        groups = defaultdict(list)
        for bounds, thb_cell, reference_cell, _ in batch:
            first = self._thb_restriction(space, coefficients, thb_cell, bounds)
            second = restriction(reference_cell, bounds, self.quadrature_order)
            volume = float(np.prod(np.diff(bounds, axis=1)))
            groups[(first[0], second[0])].append((first, second, volume))
        total = np.zeros(8)
        for (keys_a, keys_b), items in groups.items():
            factors_a = [thb_axis_factors(key) for key in keys_a]
            factors_b = [axis_factors(key) for key in keys_b]
            coefficients_a = np.stack([item[0][1] for item in items])
            coefficients_b = np.stack([item[1][1] for item in items])
            values_a = field_values(coefficients_a, [factor[0] for factor in factors_a])
            values_b = field_values(coefficients_b, [factor[0] for factor in factors_b])
            unit_weights = np.kron(factors_a[2][2], np.kron(factors_a[1][2], factors_a[0][2]))
            weights = np.array([item[2] for item in items])[:, None] * unit_weights
            total[:5] += (
                np.sum(weights * values_a**2),
                np.sum(weights * values_b**2),
                np.sum(weights * values_a * values_b),
                np.sum(weights * (values_a - values_b) ** 2),
                np.sum(weights * (values_a + values_b) ** 2),
            )
            for axis in range(3):
                first = [factor[0] for factor in factors_a]
                second = [factor[0] for factor in factors_b]
                first[axis] = factors_a[axis][1]
                second[axis] = factors_b[axis][1]
                gradient_a = (
                    field_values(coefficients_a, first) / np.array([item[0][2][axis] for item in items])[:, None]
                )
                gradient_b = (
                    field_values(coefficients_b, second) / np.array([item[1][2][axis] for item in items])[:, None]
                )
                total[5] += np.sum(weights * (gradient_a - gradient_b) ** 2)
                total[6] += np.sum(weights * (gradient_a + gradient_b) ** 2)
            total[7] += sum(item[2] for item in items)
        return total

    def evaluate(self, field):
        "Compute broken H1 errors against the finite reference."

        state = field if isinstance(field, dict) else read_pickle(field)
        space = Space.from_dict(state["space"])
        self.quadrature_order = max(space.p, self.reference_degree) + 1
        coefficients = np.asarray(state["coefficients"], dtype=np.float64)
        self.local_coefficients.clear()
        tree = self._thb_tree(space)
        volume = integrate_batches(
            common_cells(tree, self.reference), lambda batch: self._volume_sums(batch, space, coefficients), 8
        )
        sign = 1 if volume[2] >= 0 else -1
        choice = 0 if sign == 1 else 1
        gradient_sq = float(volume[5 + choice])
        self.local_coefficients.clear()
        return {
            "p": int(state["p"]),
            "iter": int(state["iter"]),
            "Ndof": len(state["free_ids"]),
            "dg_error": float(np.sqrt(float(volume[3 + choice]) + gradient_sq)),
            "l2_error": float(np.sqrt(volume[3 + choice])),
            "gradient_error": float(np.sqrt(gradient_sq)),
        }

def write_errors(path, records):
    """Atomically save completed offline comparisons in their result directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        writer.writerows({key: row[key] for key in ERROR_FIELDS} for row in records)
    os.replace(temporary, path)

def run():
    """Measure the error of each supplied field."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-field", type=Path, required=True)
    parser.add_argument("--fields", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first = read_pickle(args.fields[0])
    evaluator = ReferenceEvaluator(
        args.reference_field, first["configuration"]["initial_breaks"]
    )
    records = []
    for field in args.fields:
        records.append(evaluator.evaluate(field))
        write_errors(args.output, records)

if __name__ == "__main__":
    run()
