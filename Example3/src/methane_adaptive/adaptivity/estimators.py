"""Use the molecular estimators with this example's functions and worker settings."""

from functools import partial

from iga_common.molecular import estimators
from iga_common.molecular.interior_faces import InteriorFaces
from methane_adaptive.physics.functionals import pz81_lda
from methane_adaptive.runtime.parallel import map_element_blocks

_interior_faces = InteriorFaces()

compute_methane_support_indicator = partial(
    estimators.compute_ks_support_indicator,
    map_element_blocks=map_element_blocks, interior_faces=_interior_faces, pz81_lda=pz81_lda,
)
compute_independent_hartree_support_indicator = partial(
    estimators.compute_independent_hartree_support_indicator,
    map_element_blocks=map_element_blocks, interior_faces=_interior_faces,
)
