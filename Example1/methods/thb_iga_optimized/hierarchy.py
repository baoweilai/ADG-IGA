"""Local three-dimensional THB spaces and exact coefficient transfer.

The active hierarchy follows the construction used in c-f-h/pyiga.
"""

from itertools import product

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix

def knot_prolongation(knots, degree, insertions):
    """Build exact dyadic knot insertion using sparse local Boehm coefficient rows."""

    knots = np.asarray(knots, dtype=float).copy()
    count = len(knots) - degree - 1
    rows = [{index: 1.0} for index in range(count)]
    for coordinate in insertions:
        span = int(np.searchsorted(knots, coordinate, side="right")) - 1
        begin = span - degree + 1
        replacement = []
        for index in range(begin, span + 1):
            alpha = (coordinate - knots[index]) / (knots[index + degree] - knots[index])
            left, right = rows[index - 1], rows[index]
            row = {
                column: alpha * right.get(column, 0.0) + (1.0 - alpha) * left.get(column, 0.0)
                for column in left.keys() | right.keys()
            }
            replacement.append({column: value for column, value in row.items() if value != 0.0})
        rows[begin:span] = replacement
        knots = np.insert(knots, span + 1, coordinate)
    indices, values, offsets = [], [], [0]
    for row in rows:
        for column in sorted(row):
            indices.append(column)
            values.append(row[column])
        offsets.append(len(indices))
    return csr_matrix((values, indices, offsets), shape=(len(rows), count))

class Space:
    """A dyadically refined, strict T-admissible THB space of class two."""

    def __init__(self, p, breaks3):
        self.p = int(p)
        self.breaks3 = tuple(np.asarray(b, dtype=float).copy() for b in breaks3)
        self.breaks = [self.breaks3]
        self.knots = [self._make_knots(self.breaks3)]
        shape = tuple(len(b) - 1 for b in self.breaks3)
        self.active = [set(product(*(range(n) for n in shape)))]
        self.deactivated = [set()]
        self.actfun = [set(product(*(range(n + self.p) for n in shape)))]
        self.deactfun = [set()]
        self._prolongation = []
        self._child_axis = []
        self._parent_axis = []
        self._clear_cache()

    def _clear_cache(self):
        self._cells = None
        self._labels = None
        self._label_ids = None
        self._cell_cache = {}
        self._free_ids = None
        self._eligible_cache = None
        if not hasattr(self, "_basis_cache"):
            self._basis_cache = {}
        if not hasattr(self, "_children_cache"):
            self._children_cache = {}

    @property
    def numlevels(self):
        return len(self.active)

    @property
    def cells(self):
        if self._cells is None:
            self._cells = tuple((l, *c) for l, cells in enumerate(self.active) for c in sorted(cells))
        return self._cells

    @property
    def labels(self):
        if self._labels is None:
            self._labels = tuple((l, *f) for l, funcs in enumerate(self.actfun) for f in sorted(funcs))
            self._label_ids = {f: i for i, f in enumerate(self._labels)}
        return self._labels

    @property
    def numdofs(self):
        return len(self.labels)

    def _make_knots(self, breaks3):
        return tuple(
            np.concatenate((np.repeat(b[0], self.p + 1), b[1:-1], np.repeat(b[-1], self.p + 1))) for b in breaks3
        )

    def extents(self, cell):
        level, *indices = cell
        return np.array([(self.breaks[level][d][i], self.breaks[level][d][i + 1]) for d, i in enumerate(indices)])

    cell_bounds = extents

    def _shape(self, level):
        return tuple(len(b) - 1 for b in self.breaks[level])

    def _support(self, level, functions):
        shape = self._shape(level)
        out = set()
        for f in functions:
            out.update(product(*(range(max(i - self.p, 0), min(i + 1, n)) for i, n in zip(f, shape))))
        return out

    def _supported_in(self, cells):
        out = set()
        for c in cells:
            out.update(product(*(range(i, i + self.p + 1) for i in c)))
        return out

    def _add_level(self):
        level = self.numlevels - 1
        fine = []
        for b in self.breaks[level]:
            points = np.empty(2 * len(b) - 1)
            points[::2] = b
            points[1::2] = 0.5 * (b[:-1] + b[1:])
            fine.append(points)
        self.breaks.append(tuple(fine))
        self.knots.append(self._make_knots(fine))
        ps = []
        for d in range(3):
            knots = self.knots[level][d]
            ps.append(knot_prolongation(knots, self.p, fine[d][1::2]))
        self._prolongation.append(tuple(ps))
        child_axes = []
        parent_axes = []
        for matrix in ps:
            csc = matrix.tocsc()
            child_axes.append(
                tuple(
                    tuple(
                        zip(csc.indices[csc.indptr[j] : csc.indptr[j + 1]], csc.data[csc.indptr[j] : csc.indptr[j + 1]])
                    )
                    for j in range(csc.shape[1])
                )
            )
            parent_axes.append(
                tuple(tuple(matrix.indices[matrix.indptr[j] : matrix.indptr[j + 1]]) for j in range(matrix.shape[0]))
            )
        self._child_axis.append(tuple(child_axes))
        self._parent_axis.append(tuple(parent_axes))
        self.active.append(set())
        self.deactivated.append(set())
        self.actfun.append(set())
        self.deactfun.append(set())
        self._eligible_cache = None

    def _children(self, level, f):
        key = (level, f)
        if key not in self._children_cache:
            columns = [axis[i] for axis, i in zip(self._child_axis[level], f)]
            self._children_cache[key] = {
                (int(ix), int(iy), int(iz)): float(wx * wy * wz) for (ix, wx), (iy, wy), (iz, wz) in product(*columns)
            }
        return self._children_cache[key]

    def _cell_children(self, cells):
        return {child for c in cells for child in product(*(range(2 * i, 2 * i + 2) for i in c))}

    def _closure_recursive(self, level, marked):
        if level == 0:
            return
        support_extension = self._support(level, self._supported_in(marked.get(level, set())))
        parents = {tuple(i // 2 for i in c) for c in support_extension}
        neighbors = parents & self.active[level - 1]
        if neighbors:
            marked[level - 1] = marked.get(level - 1, set()) | neighbors
            self._closure_recursive(level - 1, marked)

    def cell_data(self, cell):
        """Return local tensor rows, canonical THB columns and extraction."""
        cell = tuple(int(i) for i in cell)
        if cell in self._cell_cache:
            return self._cell_cache[cell]
        level, *c = cell
        c = tuple(c)
        rows = tuple(product(*(range(i, i + self.p + 1) for i in c)))
        row_ids = {f: i for i, f in enumerate(rows)}
        self.labels
        ids = []
        columns = []
        allowed_by_level = {
            fine: self._supported_in([tuple(i // 2 ** (level - fine) for i in c)]) for fine in range(1, level + 1)
        }
        if self._eligible_cache is None:
            self._eligible_cache = tuple(
                active | deactivated for active, deactivated in zip(self.actfun, self.deactfun)
            )
        truncated_by_level = self._eligible_cache
        for coarse in range(level + 1):
            ancestor = tuple(i // 2 ** (level - coarse) for i in c)
            candidates = self._supported_in([ancestor]) & self.actfun[coarse]
            for f in sorted(candidates):
                terms = {f: 1.0}
                for fine in range(coarse + 1, level + 1):
                    allowed = allowed_by_level[fine]
                    truncated = truncated_by_level[fine]
                    expanded = {}
                    for parent, value in terms.items():
                        for child, weight in self._children(fine - 1, parent).items():
                            if child in allowed and child not in truncated:
                                expanded[child] = expanded.get(child, 0.0) + value * weight
                    terms = expanded
                    if not terms:
                        break
                if terms:
                    column = np.zeros(len(rows))
                    for j, value in terms.items():
                        column[row_ids[j]] = value
                    ids.append(self._label_ids[(coarse, *f)])
                    columns.append(column)
        order = np.argsort(ids)
        out = (
            np.asarray(rows),
            np.asarray(ids, dtype=int)[order],
            np.asarray(columns).T[:, order],
        )
        self._cell_cache[cell] = out
        return out

    @property
    def free_ids(self):
        """Eliminate precisely those THB functions with nonzero boundary trace."""
        if self._free_ids is None:
            boundary = set()
            for cell in self.cells:
                level, *c = cell
                shape = self._shape(level)
                faces = [(d, 0) for d in range(3) if c[d] == 0]
                faces += [(d, shape[d] + self.p - 1) for d in range(3) if c[d] == shape[d] - 1]
                if faces:
                    rows, ids, coefficients = self.cell_data(cell)
                    for d, index in faces:
                        trace = np.any(coefficients[rows[:, d] == index] != 0.0, axis=0)
                        boundary.update(int(i) for i in ids[trace])
            self._free_ids = np.asarray([i for i in range(self.numdofs) if i not in boundary], dtype=int)
        return self._free_ids

    def refine(self, marked):
        """Mark mother-level support cells and apply strict T-admissible closure."""
        level_cells = {}
        for i in marked:
            level, *f = self.labels[int(i)]
            selected = self._support(level, [tuple(f)]) & self.active[level]
            level_cells.setdefault(level, set()).update(selected)
        level_cells = {level: cells for level, cells in level_cells.items() if cells}
        target = Space.__new__(Space)
        target.p = self.p
        target.breaks3 = self.breaks3
        target.breaks = list(self.breaks)
        target.knots = list(self.knots)
        target._prolongation = list(self._prolongation)
        target._child_axis = list(self._child_axis)
        target._parent_axis = list(self._parent_axis)
        for name in ("active", "deactivated", "actfun", "deactfun"):
            setattr(target, name, [set(group) for group in getattr(self, name)])
        target._clear_cache()
        target._children_cache = dict(self._children_cache)
        target._basis_cache = dict(self._basis_cache)
        max_level = max(level_cells)
        while target.numlevels < max_level + 2:
            target._add_level()
        for level in range(target.numlevels):
            target._closure_recursive(level, level_cells)
        children = {}
        for level, selected in level_cells.items():
            target.active[level] -= selected
            target.deactivated[level] |= selected
            children[level + 1] = target._cell_children(selected)
            target.active[level + 1] |= children[level + 1]
        for level in range(target.numlevels - 1):
            selected = level_cells.get(level, set())
            candidates = target._supported_in(selected) & target.actfun[level]
            deactivate = {f for f in candidates if not target._support(level, [f]) & target.active[level]}
            target.actfun[level] -= deactivate
            target.deactfun[level] |= deactivate
            fine_cells = target.active[level + 1] | target.deactivated[level + 1]
            candidates = target._supported_in(children.get(level + 1, set()))
            target.actfun[level + 1] |= {f for f in candidates if target._support(level + 1, [f]) <= fine_cells}
        target._clear_cache()
        return target

    def transfer_from(self, old, coefficients):
        """Transfer a complete THB vector exactly through nested knot insertion."""
        coefficients = np.asarray(coefficients, dtype=float)
        self.labels
        old.labels
        needed = [set(funcs) for funcs in self.actfun]
        for level in reversed(range(self.numlevels - 1)):
            for f in needed[level + 1]:
                parents = [axis[i] for axis, i in zip(self._parent_axis[level], f)]
                needed[level].update(product(*parents))
        current = {f: float(coefficients[old._label_ids[(0, *f)]]) for f in old.actfun[0] & needed[0]}
        result = np.zeros(self.numdofs)
        for level in range(self.numlevels):
            if level > 0:
                expanded = {}
                truncated = old.actfun[level] | old.deactfun[level] if level < old.numlevels else set()
                for parent, value in current.items():
                    for child, weight in self._children(level - 1, parent).items():
                        if child in needed[level] and child not in truncated:
                            expanded[child] = expanded.get(child, 0.0) + value * weight
                if level < old.numlevels:
                    for f in old.actfun[level] & needed[level]:
                        expanded[f] = float(coefficients[old._label_ids[(level, *f)]])
                current = expanded
            for f in self.actfun[level]:
                result[self._label_ids[(level, *f)]] = current.get(f, 0.0)
        return result

    def _basis(self, level, axis, derivative):
        key = (level, axis, derivative)
        if key not in self._basis_cache:
            knots = self.knots[level][axis]
            function = BSpline(knots, np.eye(len(knots) - self.p - 1), self.p)
            self._basis_cache[key] = function.derivative(derivative)
        return self._basis_cache[key]

    def evaluate(self, coefficients, points, derivative=(0, 0, 0)):
        """Evaluate the saved THB field or a physical-coordinate derivative."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        values = np.empty(len(points))
        groups = {}
        for j, point in enumerate(points):
            level = 0
            while True:
                b3 = self.breaks[level]
                c = tuple(min(np.searchsorted(b, x, side="right") - 1, len(b) - 2) for x, b in zip(point, b3))
                if c in self.active[level]:
                    groups.setdefault((level, *c), []).append(j)
                    break
                level += 1
        if any(order > self.p for order in derivative):
            return np.zeros(len(points))
        coefficients = np.asarray(coefficients)
        for cell, js in groups.items():
            rows, ids, extraction = self.cell_data(cell)
            local = extraction @ coefficients[ids]
            factors = [self._basis(cell[0], d, derivative[d])(points[js, d])[:, rows[:, d]] for d in range(3)]
            values[js] = (factors[0] * factors[1] * factors[2]) @ local
        return values

    def to_dict(self):
        "Return the active hierarchy."
        return {
            "p": self.p,
            "breaks3": [b.tolist() for b in self.breaks3],
            "active": [sorted(s) for s in self.active],
            "deactivated": [sorted(s) for s in self.deactivated],
            "actfun": [sorted(s) for s in self.actfun],
            "deactfun": [sorted(s) for s in self.deactfun],
        }

    @classmethod
    def from_dict(cls, state):
        out = cls(state["p"], state["breaks3"])
        while out.numlevels < len(state["active"]):
            out._add_level()
        for name in ("active", "deactivated", "actfun", "deactfun"):
            setattr(out, name, [set(tuple(f) for f in group) for group in state[name]])
        out._clear_cache()
        return out
