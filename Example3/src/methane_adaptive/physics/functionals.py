"""Apply the shared density and LDA formulas with this example's worker settings."""

from functools import partial

from iga_common.physics import functionals
from iga_common.physics.functionals import EnergyComponents, FloatArray, compute_total_energy, density_residual
from methane_adaptive.runtime.parallel import map_element_blocks

compute_density = partial(functionals.compute_density, map_element_blocks=map_element_blocks)
density_matrix_energy = partial(functionals.density_matrix_energy, map_element_blocks=map_element_blocks)
pz81_lda = partial(functionals.pz81_lda, map_element_blocks=map_element_blocks)
