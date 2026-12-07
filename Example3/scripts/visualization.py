"Sample molecular density and mesh sections."

import numpy as np
from scipy.io import savemat

from methane_adaptive.discretization.mesh import enumerate_active_elements
from Example3.scripts.orbital_errors import load_field
from Example3.scripts.sample_density import aligned_boxes, sample_density, slice_rectangles

def mesh_boxes(field, config):
    """Use the actual active cell geometry of one accepted occupied field."""
    mesh = enumerate_active_elements(field.patches, config.root_cuts)
    boxes, _ = aligned_boxes(field.patches, mesh, config.contract())
    return mesh, boxes

def export_visualization(output, spec, configs):
    """Export methane density and the two mesh sections."""
    config = configs[spec["reference_case"]]
    path = output / "calculations" / spec["reference_case"] / "fields" / f"q{spec['density_iteration']:02d}.h5"
    field = load_field(path)
    mesh, boxes = mesh_boxes(field, config)
    axis = np.linspace(-4.0, 4.0, 201)
    axes = (axis, axis, axis)
    density = sample_density(field.patches, mesh, field.coefficients, axes, config.occupancy, boxes)
    directory = output / "visualization"
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "x": axes[0],
        "y": axes[1],
        "z": axes[2],
        "rho": density.transpose(1, 0, 2),
        "centers": config.centers,
        "slice_plus": slice_rectangles(boxes, 1),
        "slice_minus": slice_rectangles(boxes, -1),
    }
    filename = "reference.mat"
    savemat(directory / filename, data, do_compression=True)
