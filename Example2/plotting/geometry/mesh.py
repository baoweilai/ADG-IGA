"""Plot the LiH Kohn-Sham and Hartree mesh sections."""
from matplotlib.collections import LineCollection
from scipy.io import loadmat

from Example2.plotting.common.style import panel

def plot_section(path, output, name, size, padding, linewidth):
    """Draw the saved cross-section rectangles without axes or a legend."""
    data = loadmat(path, simplify_cells=True)
    figure, axis = panel()
    figure.set_size_inches(size / 72, size / 72)
    inset = padding / size
    axis.set_position([inset, inset, 1 - 2 * inset, 1 - 2 * inset])
    lines = [((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))
             for x0, x1, y0, y1 in data["rectangles"]]
    axis.add_collection(LineCollection(lines, colors="#3C405B", linewidths=linewidth))
    axis.set_xlim(data["domain"][:2])
    axis.set_ylim(data["domain"][2:4])
    axis.set_aspect("equal")
    axis.set_axis_off()
    output.save(figure, name)

def plot_meshes(study, output):
    """Draw the three Q10 Kohn-Sham cuts and the comparable-DoF pair."""
    folder = study.root / "mesh"
    for degree in (1, 2, 3):
        name = f"mesh_ks_p{degree}"
        plot_section(folder / f"{name}_q10.mat", output, f"{name}.pdf", 216, 3.24, 0.45)
    for name in ("mesh_ks_q09", "mesh_hartree_q05"):
        plot_section(folder / f"{name}.mat", output, f"{name}.pdf", 244, 4, 0.37)
