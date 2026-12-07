"""Plot the methane manuscript panels."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from iga_common.plotting import FinalOutput, matlab_command, matlab_path

def render(data_root, destination):
    """Draw the selected molecular panels and finalize their PDF typography."""
    from Example3.plotting.common.data import Study
    from Example3.plotting.common.style import apply_style
    from Example3.plotting.convergence.plots import plot_energy_error, plot_occupied_errors
    from Example3.plotting.convergence.theta import plot_theta
    from Example3.plotting.density.surface import plot_density_surface
    from Example3.plotting.geometry.mesh import plot_mesh
    from Example3.plotting.performance.timing import plot_timing

    study = Study(data_root)
    apply_style()
    output = FinalOutput(destination, {
        "energy_convergence.pdf": "energy_degree.pdf",
        "mesh_y_z.pdf": "methane_mesh_y_z.pdf",
        "mesh_y_minus_z.pdf": "methane_mesh_y_minus_z.pdf",
        "density_3d.pdf": "methane_density.pdf",
        **{f"timing_p{degree}.pdf": f"timing_p{degree}_theta3.pdf" for degree in (1, 2, 3)},
    })
    plot_energy_error(study.convergence, output)
    plot_timing(study, output)
    plot_theta(study, output)
    plot_mesh(study, output)
    plot_density_surface(study, output)
    matlab_output = matlab_path(destination)
    matlab_data = matlab_path(data_root)
    matlab_command(ROOT / "scripts", f"plot_preconditioners({matlab_output}, {matlab_data})")
    matlab_command(ROOT / "schur_sparsity", f"plot_sparsity({matlab_output}, {matlab_data})")
    apply_style()
    plot_occupied_errors(study.convergence, destination)

def main():
    """Draw this molecule's panels from saved data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "result")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    render(args.data, args.output)

if __name__ == "__main__":
    main()
