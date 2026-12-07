"""Read this molecule's fields and measure occupied-space errors."""

from iga_common import molecular_errors
from iga_common.molecular_errors import prepare_reference
from methane_adaptive.persistence.storage import _read_patches
from methane_adaptive.runtime.parallel import map_element_blocks

def load_field(path):
    return molecular_errors.load_field(path, _read_patches)

def compare_fields(current, reference, penalty):
    return molecular_errors.compare_fields(current, reference, penalty, map_element_blocks)
