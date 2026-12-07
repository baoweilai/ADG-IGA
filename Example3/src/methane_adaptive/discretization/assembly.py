"""Use the shared assembly with this example's worker settings."""

from functools import partial

from iga_common.discretization.assembly import FacePiecePlan, FaceTemplate, InterfacePlan, external_potential, patch_matrix_key
from iga_common.molecular import assembly
from iga_common.molecular.assembly import StaticOperators, trim_interface_cache, trim_volume_cache
from methane_adaptive.runtime.parallel import map_element_blocks

assemble_interfaces = partial(assembly.assemble_interfaces, map_element_blocks=map_element_blocks)
assemble_static_operators = partial(assembly.assemble_static_operators, map_element_blocks=map_element_blocks)
assemble_local_potential = partial(assembly.assemble_local_potential, map_element_blocks=map_element_blocks)
