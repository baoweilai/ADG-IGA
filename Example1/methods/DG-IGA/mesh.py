"""Split complete tensor-product patches into eight dyadic children."""

from dataclasses import replace
from itertools import product

import bootstrap
import numpy as np
import workflow

from atom_adaptive.discretization.bspline import open_uniform_knots
from atom_adaptive.discretization.mesh import assign_dofs, clone_patch, make_patch
from IGA.mesh import free_spaces
from IGA.mesh import restriction as restriction

DOMAIN = np.array([-2.0, 2.0] * 3)

def initial_mesh(degree):
    """Build the common 27-patch initial grid through the ADG constructor."""

    return workflow.initial_mesh(workflow.example_config(degree))

def faces(patches):
    """Sweep face rectangles and retain the canonical plane/patch ordering."""

    planes = {}
    for index, patch in enumerate(patches):
        for axis in range(3):
            tangents = [i for i in range(3) if i != axis]
            rectangle = tuple(patch.box[2 * i + side] for i in tangents for side in (0, 1))
            for side in (0, 1):
                key = axis, float(patch.box[2 * axis + side])
                planes.setdefault(key, [[], []])[side].append((index, rectangle))
    for (axis, fixed), sides in sorted(planes.items()):
        if not sides[0] or not sides[1]:
            continue
        events = []
        for side, rectangles in enumerate(sides):
            for index, rectangle in rectangles:
                events.append((rectangle[0], 1, side, index, rectangle))
                events.append((rectangle[1], 0, side, index, rectangle))
        active = [{}, {}]
        overlaps = []
        for _, entering, side, index, rectangle in sorted(events):
            if not entering:
                del active[side][index]
                continue
            for other, bounds in active[1 - side].items():
                lower = max(rectangle[2], bounds[2])
                upper = min(rectangle[3], bounds[3])
                if upper > lower:
                    overlap = np.array(((max(rectangle[0], bounds[0]), min(rectangle[1], bounds[1])), (lower, upper)))
                    first, second = (index, other) if side else (other, index)
                    overlaps.append((first, second, overlap))
            active[side][index] = rectangle
        for first, second, overlap in sorted(overlaps, key=lambda pair: pair[:2]):
            yield first, second, axis, fixed, overlap

def split_mesh(patches, marked, disparity, topology):
    """Apply patch splitting and neighbor closure for the chosen level disparity."""

    selected = set(int(i) for i in marked)
    changed = True
    while changed:
        changed = False
        for first, second, *_ in topology:
            a = patches[first].level + int(first in selected)
            b = patches[second].level + int(second in selected)
            coarse = first if a < b else second
            if abs(a - b) > disparity and coarse not in selected:
                selected.add(coarse)
                changed = True
    result = []
    uid = max(p.uid for p in patches) + 1
    for index, patch in enumerate(patches):
        if index not in selected:
            result.append(clone_patch(patch))
            continue
        midpoint = (patch.box[0::2] + patch.box[1::2]) / 2
        for signs in product((0, 1), repeat=3):
            box = patch.box.copy()
            for axis, side in enumerate(signs):
                box[2 * axis + (0 if side else 1)] = midpoint[axis]
            child = make_patch(uid, patch.coarse_index, box, patch.element_counts, patch.degree, 0)
            result.append(replace(child, parent_uid=patch.uid, level=patch.level + 1))
            uid += 1
    return tuple(assign_dofs(result)), len(selected)

def axis_knots(patch, axis):
    """Return physical open knots for one complete patch axis."""

    lo, hi = patch.box[2 * axis : 2 * axis + 2]
    return lo + (hi - lo) * open_uniform_knots(int(patch.element_counts[axis]), patch.degree)

def spaces(patches):
    """Remove physical Dirichlet coefficients before applying continuity constraints."""

    return free_spaces(patches, DOMAIN)
