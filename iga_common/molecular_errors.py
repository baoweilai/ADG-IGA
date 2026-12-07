"Compare occupied orbitals on the common dyadic DG partition."

import json
from dataclasses import dataclass
from types import SimpleNamespace

import h5py
import numpy as np

from iga_common.discretization.bspline import bspline_local_values
from iga_common.discretization.mesh import enumerate_active_elements
from iga_common.discretization.quadrature import gauss_legendre_rule

@dataclass(frozen=True)
class ComparisonCell:
    box: np.ndarray
    level: int
    coordinate: tuple
    current: object
    reference: object

def common_partition(patches, reference):
    """Intersect independent dyadic meshes using ancestor keys and local subdivision."""
    mesh = enumerate_active_elements(patches, reference.root_cuts)
    origin = np.repeat(reference.root_cuts[0], 3)
    root_spacing = float(reference.root_cuts[1] - reference.root_cuts[0])
    cells = {}
    for element in mesh.elements:
        level = patches[element.patch_index].level
        spacing = root_spacing / 2**level
        coordinate = np.rint((element.box[0::2] - origin) / spacing).astype(int)
        key = (level, *coordinate)
        cells[key] = element
    maximum_level = max(p.level for p in patches)
    result = []
    for fine in reference.mesh.elements:
        center = 0.5 * (fine.box[0::2] + fine.box[1::2])
        level = reference.patches[fine.patch_index].level
        owner = None
        for ancestor in range(level, -1, -1):
            spacing = root_spacing / 2**ancestor
            coordinate = np.floor((center - origin) / spacing).astype(int)
            key = (ancestor, *coordinate)
            if key in cells:
                owner = cells[key]
                break
        coordinate = tuple(np.rint((fine.box[0::2] - origin) / (root_spacing / 2**level)).astype(int))
        if owner is not None:
            result.append(ComparisonCell(fine.box, level, coordinate, owner, fine))
            continue
        stack = [(level, coordinate)]
        while stack:
            child_level, child_coordinate = stack.pop()
            key = (child_level, *child_coordinate)
            if key in cells:
                spacing = root_spacing / 2**child_level
                lower = origin + spacing * np.asarray(child_coordinate)
                box = np.column_stack((lower, lower + spacing)).ravel()
                result.append(ComparisonCell(box, child_level, child_coordinate, cells[key], fine))
            elif child_level < maximum_level:
                for offset in np.ndindex(2, 2, 2):
                    next_coordinate = tuple(2 * child_coordinate[a] + offset[a] for a in range(3))
                    stack.append((child_level + 1, next_coordinate))
    return tuple(result)

def common_faces(cells):
    "Match unequal neighboring faces."
    lookup = {(cell.level, *cell.coordinate): i for i, cell in enumerate(cells)}
    faces = []
    for index, cell in enumerate(cells):
        for axis in range(3):
            for side in (-1, 1):
                fixed = cell.box[2 * axis + int(side == 1)]
                neighbor = list(cell.coordinate)
                neighbor[axis] += side
                other_index = None
                for level in range(cell.level, -1, -1):
                    ratio = 2 ** (cell.level - level)
                    coordinate = tuple(value // ratio for value in neighbor)
                    key = (level, *coordinate)
                    if key in lookup:
                        other_index = lookup[key]
                        break
                if other_index is None:
                    continue
                other = cells[other_index]
                if other.level == cell.level and side == -1:
                    continue
                if (
                    cell.current.patch_index == other.current.patch_index
                    and cell.reference.patch_index == other.reference.patch_index
                ):
                    continue
                tangents = [a for a in range(3) if a != axis]
                bounds = np.array([cell.box[2 * a + edge] for a in tangents for edge in (0, 1)])
                faces.append((index, other_index, axis, fixed, bounds))
    return tuple(faces)

def load_field(path, read_patches):
    "Read the mesh and occupied orbitals."
    with h5py.File(path) as handle:
        state = handle["state"]
        patches = read_patches(state["ks_patches"])
        orbitals = np.asarray(state["orbitals"])
        iteration = int(state.attrs["iteration"])
        history = json.loads(handle["history_json"][()].decode())
    return SimpleNamespace(patches=patches, coefficients=orbitals, iteration=iteration, history=history[-1])

def axis_factors(patch, axis, cell, coordinates, cache, gradients):
    """Share scale-free open-knot factors across equal local spline patterns."""
    count = int(patch.element_counts[axis])
    degree = patch.degree
    length = patch.box[2 * axis + 1] - patch.box[2 * axis]
    parameters = np.clip((coordinates - patch.box[2 * axis]) / length, 0.0, 1.0)
    local = count * parameters - cell
    key = (degree, min(cell, degree), min(count - 1 - cell, degree), local.tobytes())
    derivative_order = int(gradients)
    retained = cache.get(key)
    if retained is None or retained[0] < derivative_order:
        ids = np.arange(cell, cell + degree + 1)
        values, first, _ = bspline_local_values(
            patch.knots[axis], degree, ids, parameters, derivative_order=derivative_order
        )
        retained = (derivative_order, values, first / count)
        cache[key] = retained
    return retained[1], retained[2] * (count / length) if gradients else None

def evaluate_tensor(patch, cell, coordinates, coefficients, cache, gradients):
    """Evaluate all occupied fields while sharing the gradient contractions."""
    factors = [axis_factors(patch, axis, cell[axis], coordinates[axis], cache, gradients) for axis in range(3)]
    (bx, dx), (by, dy), (bz, dz) = factors
    occupied = coefficients.shape[1]
    tensor = coefficients.reshape((patch.degree + 1,) * 3 + (occupied,), order="F")
    x = np.einsum("ai,ijko->ajko", bx, tensor)
    xy = np.einsum("bj,ajko->abko", by, x)

    def finish(value, z):
        return np.einsum("ck,abko->abco", z, value).reshape(-1, occupied, order="F")

    values = finish(xy, bz)
    if not gradients:
        return values, None
    dx_y = np.einsum("bj,ajko->abko", by, np.einsum("ai,ijko->ajko", dx, tensor))
    x_dy = np.einsum("bj,ajko->abko", dy, x)
    gradient = np.stack((finish(dx_y, bz), finish(x_dy, bz), finish(xy, dz)), axis=1)
    return values, gradient

def add_products(total, current, reference, weights):
    "Accumulate the three weighted Gram matrices."
    weighted_current = weights[:, None] * current
    weighted_reference = weights[:, None] * reference
    total[0] += current.T @ weighted_current
    total[1] += reference.T @ weighted_reference
    total[2] += current.T @ weighted_reference

def prepare_reference(reference, root_cuts):
    """Retain the finite-reference mesh and reusable one-dimensional factors."""
    reference.root_cuts = np.asarray(root_cuts)
    reference.mesh = enumerate_active_elements(reference.patches, root_cuts)
    reference.basis_cache = {}
    return reference

def compare_fields(current, reference, penalty, map_element_blocks):
    """Integrate occupied-space errors on common cells after alignment."""

    cells = common_partition(current.patches, reference)
    order = max(p.degree for p in (*current.patches, *reference.patches)) + 1
    occupied = current.coefficients.shape[1]
    rule, rule_weights = gauss_legendre_rule(order)
    basis_cache = reference.basis_cache
    volume_x = np.tile(np.arange(order), order * order)
    volume_y = np.tile(np.repeat(np.arange(order), order), order)
    volume_z = np.repeat(np.arange(order), order * order)
    face_x = np.tile(np.arange(order), order)
    face_y = np.repeat(np.arange(order), order)

    def field(state, element, coordinates, gradients):
        return evaluate_tensor(
            state.patches[element.patch_index],
            element.indices,
            coordinates,
            state.coefficients[element.dofs],
            basis_cache,
            gradients,
        )

    def volume_block(first, stop):
        total = np.zeros((2, 3, occupied, occupied))
        for index in range(first, stop):
            cell = cells[index]
            scale = 0.5 * (cell.box[1::2] - cell.box[0::2])
            midpoint = 0.5 * (cell.box[1::2] + cell.box[0::2])
            coordinates = tuple(midpoint[axis] + scale[axis] * rule for axis in range(3))
            weights = (
                (scale[0] * rule_weights)[volume_x]
                * (scale[1] * rule_weights)[volume_y]
                * (scale[2] * rule_weights)[volume_z]
            )
            value, gradient = field(current, cell.current, coordinates, True)
            ref_value, ref_gradient = field(reference, cell.reference, coordinates, True)
            add_products(total[0], value, ref_value, weights)
            add_products(
                total[1], gradient.reshape(-1, occupied), ref_gradient.reshape(-1, occupied), np.repeat(weights, 3)
            )
        return total

    volume = sum(map_element_blocks(volume_block, len(cells), 4, 64), np.zeros((2, 3, occupied, occupied)))
    faces = common_faces(cells)

    def face_block(first, stop):
        total = np.zeros((3, occupied, occupied))
        for index in range(first, stop):
            i, j, axis, fixed, bounds = faces[index]
            tangents = [a for a in range(3) if a != axis]
            coordinates = [None] * 3
            coordinates[axis] = np.asarray([fixed])
            coordinates[tangents[0]] = 0.5 * ((bounds[1] - bounds[0]) * rule + bounds[1] + bounds[0])
            coordinates[tangents[1]] = 0.5 * ((bounds[3] - bounds[2]) * rule + bounds[3] + bounds[2])
            weights = rule_weights[face_x] * rule_weights[face_y]
            weights *= (bounds[1] - bounds[0]) * (bounds[3] - bounds[2]) / 4.0
            q_i, q_j = cells[i].current, cells[j].current
            r_i, r_j = cells[i].reference, cells[j].reference
            jump = np.zeros((weights.size, occupied))
            ref_jump = np.zeros_like(jump)
            if q_i.patch_index != q_j.patch_index:
                jump = field(current, q_i, coordinates, False)[0] - field(current, q_j, coordinates, False)[0]
            if r_i.patch_index != r_j.patch_index:
                ref_jump = field(reference, r_i, coordinates, False)[0] - field(reference, r_j, coordinates, False)[0]
            h_i = cells[i].box[2 * axis + 1] - cells[i].box[2 * axis]
            h_j = cells[j].box[2 * axis + 1] - cells[j].box[2 * axis]
            weight = penalty * (1 / h_i + 1 / h_j)
            add_products(total, jump, ref_jump, weight * weights)
        return total

    jump = sum(map_element_blocks(face_block, len(faces), 4, 64), np.zeros((3, occupied, occupied)))
    grams = np.stack((volume[0], volume[1], jump))
    left, _, right = np.linalg.svd(volume[0, 2])
    rotation = left @ right
    squares = []
    for q, r, cross in grams:
        difference = rotation.T @ q @ rotation + r - rotation.T @ cross - cross.T @ rotation
        squares.append(np.maximum(np.diag(difference), 0.0))
    l2, gradient, trace = squares
    combined_dg = float(np.sqrt(np.sum(0.5 * gradient + trace)))
    components = np.sqrt(squares)
    full_dg = float(np.sqrt(np.sum(components**2)))
    return combined_dg, full_dg
