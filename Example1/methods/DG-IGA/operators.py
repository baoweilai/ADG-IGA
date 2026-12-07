"""Reuse singular Coulomb integration while imposing continuous patch traces."""

from dataclasses import dataclass
import bootstrap
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from atom_adaptive.configuration.model import build_atom_config
from IGA.assembly import TensorMass, add_coulomb, patch_tensor_operators, tensor_kron

from constraints import continuity, kernel
from mesh import faces, spaces

def configuration(degree):
    """Keep the atom model, quadrature, and native table-comparison tolerance."""

    return build_atom_config(degree)

class ConstrainedMass(LinearOperator):
    """Apply P^T M P through patch-local one-dimensional factors."""

    def __init__(self, basis, mass):
        self.basis = basis
        self.local = mass
        super().__init__(dtype=np.float64, shape=(basis.shape[1],) * 2)

    def _matvec(self, values):
        return np.asarray(self.basis.T @ (self.local @ (self.basis @ values))).ravel()

    def _matmat(self, values):
        return np.asarray(self.basis.T @ (self.local @ (self.basis @ values)))

@dataclass
class Operators:
    """Store physical matrices, local elliptic blocks and constraint mappings."""

    patches: tuple
    spaces: tuple
    topology: tuple
    basis: object
    masters: np.ndarray
    constraints: object
    local_elliptic: tuple
    hamiltonian: object
    mass: object

def assemble(patches, config):
    """Assemble the Coulomb eigenproblem in the exact continuous kernel basis."""

    topology = tuple(faces(patches))
    local_spaces = spaces(patches)
    constraints = continuity(patches, local_spaces, topology)
    basis, masters = kernel(constraints)
    blocks, elliptic, factors = [], [], []
    templates = {}
    for space in local_spaces:
        matrix, mass_factors = patch_tensor_operators(space, config)
        elliptic.append(matrix.copy())
        add_coulomb(matrix, space, config, templates)
        mass = tensor_kron(mass_factors[2], tensor_kron(mass_factors[1], mass_factors[0]))
        blocks.append(matrix + config.preconditioner_shift * mass)
        factors.append(mass_factors)
    local_h = sparse.block_diag(blocks, format="csc")
    hamiltonian = (basis.T @ local_h @ basis).tocsc()
    hamiltonian.eliminate_zeros()
    hamiltonian.sort_indices()
    mass = ConstrainedMass(basis, TensorMass(local_spaces, tuple(factors)))
    return Operators(
        patches,
        local_spaces,
        topology,
        basis,
        masters,
        constraints,
        tuple(elliptic),
        hamiltonian,
        mass,
    )

def field(operators, coefficients):
    """Expand continuous coefficients into patch coefficients."""

    local = operators.basis @ np.asarray(coefficients).reshape(-1, 1)
    result = np.zeros((sum(p.dofs.size for p in operators.patches), 1))
    for space in operators.spaces:
        result[space.full_ids] = local[space.offset : space.offset + space.size]
    return {"patches": operators.patches, "orbitals": result}
