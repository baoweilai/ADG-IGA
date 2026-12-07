"""Plot the LiH manuscript panels."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from Example2.plotting.common.data import Study
from Example2.plotting.common.style import apply_style
from Example2.plotting.convergence.plots import plot_energy_error, plot_occupied_errors
from Example2.plotting.density.plane import plot_density_plane
from Example2.plotting.density.surface import plot_density_surface
from Example2.plotting.geometry.bond import plot_bond
from Example2.plotting.geometry.mesh import plot_meshes
from iga_common.plotting import FinalOutput, matlab_command, matlab_path
from Example2.penalty_study.plot import plot as plot_penalty
from Example2.plotting.performance.timing import plot_timing

def render(data_root, destination):
    """Draw the LiH figures."""
    study = Study(data_root)
    apply_style()
    output = FinalOutput(destination, {})
    plot_energy_error(study, output)
    plot_timing(study, output)
    plot_bond(study, output)
    plot_meshes(study, output)
    plot_density_plane(study, output)
    scene = study.root / "visualization" / "scene.mat"
    matlab_command(ROOT / "plotting/density", f"plot_density({matlab_path(scene)})")
    plot_density_surface(output, scene)
    plot_penalty(destination, data_root / "penalty")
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
