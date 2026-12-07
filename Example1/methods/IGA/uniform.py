"""Assemble globally smooth tensor IGA on the common nonuniform initial cells."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from atom_adaptive.discretization.bspline import open_uniform_knots
from atom_adaptive.discretization.mesh import assign_dofs, make_patch
from IGA.assembly import Hamiltonian, add_coulomb, axis_operators, patch_tensor_operators, tensor_kron
from IGA.mesh import apply_axis, expand_solution, free_spaces, restriction
import study
import workflow

class TensorMass(LinearOperator):
    """Apply the globally smooth mass using three one-dimensional factors."""

    def __init__(self, factor):
        self.factor = factor
        self.width = factor.shape[0]
        super().__init__(dtype=np.float64, shape=(self.width**3,) * 2)

    def _matmat(self, values):
        block = values.reshape(self.width, self.width, self.width, values.shape[1])
        for axis in range(3):
            block = apply_axis(self.factor, block, axis)
        return block.reshape(self.shape[0], values.shape[1])

    def _matvec(self, values):
        return self._matmat(np.asarray(values).reshape(-1, 1))[:, 0]

@dataclass
class UniformOperators:
    """Retain the smooth global basis and its exact patchwise field expansion."""

    patches: tuple
    spaces: tuple
    basis: object
    shifted: object
    mass: object
    hamiltonian: object

def make_patches(degree, level):
    "Bisect each initial physical cell level-1 times."

    initial = workflow.initial_mesh(workflow.example_config(degree))
    factor = 2 ** (level - 1)
    return tuple(
        assign_dofs(
            [make_patch(p.uid, p.coarse_index, p.box.copy(), p.element_counts * factor, degree, 0) for p in initial]
        )
    )

def global_knots(degree, level):
    """Keep simple interior knots on the uniformly refined common breakpoint grid."""

    factor = 2 ** (level - 1)
    breaks = np.concatenate(
        [
            np.linspace(a, b, factor + 1)[:-1]
            for a, b in zip(study.INITIAL_BREAKS[:-1], study.INITIAL_BREAKS[1:], strict=True)
        ]
        + [np.array([study.INITIAL_BREAKS[-1]])]
    )
    return np.concatenate((np.repeat(breaks[0], degree + 1), breaks[1:-1], np.repeat(breaks[-1], degree + 1)))

def assemble(degree, level, config):
    """Integrate the standard C^(p-1) global basis by its 27 tensor root pieces."""

    patches = make_patches(degree, level)
    spaces = free_spaces(patches, config.domain)
    knots = global_knots(degree, level)
    width = len(knots) - degree - 3
    axis_maps = {}
    for patch in patches:
        for axis in range(3):
            lo, hi = patch.box[2 * axis : 2 * axis + 2]
            key = (float(lo), float(hi), int(patch.element_counts[axis]))
            if key not in axis_maps:
                target = lo + (hi - lo) * open_uniform_knots(key[2], degree)
                axis_maps[key] = restriction(knots, target, degree)[:, 1:-1]
    maps, blocks = [], []
    templates = {}
    for space in spaces:
        patch = space.patch
        factors = [
            axis_maps[(float(patch.box[2 * axis]), float(patch.box[2 * axis + 1]), int(patch.element_counts[axis]))][
                ids
            ]
            for axis, ids in enumerate(space.axes)
        ]
        maps.append(tensor_kron(factors[2], tensor_kron(factors[1], factors[0])))
        matrix, _ = patch_tensor_operators(space, config)
        add_coulomb(matrix, space, config, templates)
        blocks.append(matrix)
    basis = sparse.vstack(maps, format="csr")
    local = sparse.block_diag(blocks, format="csc")
    shifted = (basis.T @ local @ basis).tocsc()
    shifted.eliminate_zeros()
    mass_axis = sparse.csc_matrix((width, width))
    for (lo, hi, count), mapping in axis_maps.items():
        local_mass, _ = axis_operators(count, degree, hi - lo, config.quadrature_order)
        mass_axis += mapping.T @ local_mass @ mapping
    mass = TensorMass(mass_axis.tocsc())
    return UniformOperators(patches, spaces, basis, shifted, mass, Hamiltonian(shifted, mass, config.preconditioner_shift))

def field(operators, vector):
    """Save the smooth global solution in the common complete-patch field format."""

    return expand_solution(operators.patches, operators.spaces, operators.basis @ vector)
