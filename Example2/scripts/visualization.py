"Sample molecular density and mesh sections."

import numpy as np
from scipy.io import savemat

from Example2.scripts.export_mesh import export_meshes
from Example2.scripts.orbital_errors import load_field
from lih_adaptive.discretization.mesh import enumerate_active_elements
from Example2.scripts.sample_density import aligned_boxes, sample_density

def export_visualization(output, spec, configs):
    """Export the LiH density and mesh sections."""
    config = configs[spec["reference_case"]]
    path = output / "calculations" / spec["reference_case"] / "fields" / f"q{spec['density_iteration']:02d}.h5"
    field = load_field(path)
    mesh = enumerate_active_elements(field.patches, config.root_cuts)
    boxes = aligned_boxes(field.patches, mesh, config)
    axes = (np.linspace(-4.0, 7.0, 276), np.linspace(-4.0, 4.0, 201), np.linspace(0.0, 4.0, 101))
    density = sample_density(field.patches, mesh, field.coefficients, axes, config.occupancy, boxes)
    directory = output / "visualization"
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "x": axes[0],
        "y": axes[1],
        "z": axes[2],
        "rho": density.transpose(1, 0, 2),
        "centers": config.centers,
    }
    export_meshes(output, output / "mesh")
    savemat(directory / "lih_density.mat", data, do_compression=True)
