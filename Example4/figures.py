"""Plot the benzene mesh, density and energy panels."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

def render(data, output):
    """Draw the mesh, density and energy figures."""
    from Example4.plotting.energy_convergence import main as plot_energy
    from Example4.plotting.fields import plot as plot_fields

    plot_energy(data / "energy_convergence.json", output / "energy_convergence.pdf")
    plot_fields(output, data / "visualization.npz")

def main():
    """Draw the saved benzene panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "result")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    render(args.data, args.output)

if __name__ == "__main__":
    main()
