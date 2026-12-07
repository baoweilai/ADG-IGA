"""Draw the selected adaptive KS mesh and occupied benzene density."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap, LogNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PROJECT = Path(__file__).resolve().parents[1]

MESH_WINDOW = (-6.0, 6.0, -6.0, 6.0)

def apply_style():
    """Set the density figure style."""
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 11,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.dpi": 600,
        }
    )

def section_edges(cells):
    """Clip the positive-z trace of real cells and merge coincident grid strokes."""
    bounds = np.round(cells, 12)
    section = bounds[(bounds[:, 4] <= 0.0) & (bounds[:, 5] > 0.0), :4]
    xmin, xmax, ymin, ymax = MESH_WINDOW
    section = section[(section[:, 1] > xmin) & (section[:, 0] < xmax) & (section[:, 3] > ymin) & (section[:, 2] < ymax)]
    segments = []
    for normal, lower, upper in ((0, xmin, xmax), (1, ymin, ymax)):
        tangent = 1 - normal
        groups = {}
        for cell in section:
            start = max(cell[2 * tangent], MESH_WINDOW[2 * tangent])
            stop = min(cell[2 * tangent + 1], MESH_WINDOW[2 * tangent + 1])
            for side in (0, 1):
                position = cell[2 * normal + side]
                if lower <= position <= upper:
                    groups.setdefault(position, []).append((start, stop))
        for position, intervals in sorted(groups.items()):
            merged = []
            for start, stop in sorted(intervals):
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], stop)
                else:
                    merged.append([start, stop])
            for start, stop in merged:
                edge = np.empty((2, 2))
                edge[:, normal] = position
                edge[:, tangent] = (start, stop)
                segments.append(edge)
    return np.asarray(segments)

def draw_mesh(cells, target):
    """Draw the molecular-plane KS mesh in the same local window at each level."""
    segments = section_edges(cells)
    figure = plt.figure(figsize=(3.4, 3.4), dpi=300)
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.set_aspect("equal")
    axis.set_xlim(MESH_WINDOW[:2])
    axis.set_ylim(MESH_WINDOW[2:])
    axis.set_axis_off()
    axis.add_collection(LineCollection(segments, colors="#3C405B", linewidths=0.22, antialiaseds=True, capstyle="butt"))
    figure.canvas.draw()
    box = axis.get_window_extent()
    crop = box.transformed(figure.dpi_scale_trans.inverted()).padded(2 / 72)
    figure.savefig(target, bbox_inches=crop)
    plt.close(figure)

def draw_density(data, target):
    """Draw the density surfaces and colorbar."""
    levels = data["levels"]
    opacities = [0.08, 0.20, 0.55, 0.95]
    ramp = np.array([[210, 231, 188], [68, 126, 164], [16, 136, 157]]) / 255.0
    cmap = LinearSegmentedColormap.from_list("BenzeneDensity", list(zip([0.0, 0.3, 1.0], ramp)))
    normalization = LogNorm(vmin=levels[0], vmax=levels[-1])
    figure = plt.figure(figsize=(5.8, 4.5), dpi=600)
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    axis.set_proj_type("ortho")
    axis.view_init(elev=65, azim=20)
    all_vertices = np.concatenate([data[f"vertices_{i}"] for i in range(len(levels))])
    lower, upper = all_vertices.min(axis=0), all_vertices.max(axis=0)
    center = 0.5 * (lower + upper)
    radius = 0.55 * np.max(upper - lower)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1), zoom=1.30)
    axis.set_axis_off()
    for index, (level, opacity) in enumerate(zip(levels, opacities)):
        triangles = data[f"vertices_{index}"][data[f"faces_{index}"]]
        surface = Poly3DCollection(
            triangles,
            facecolors=cmap(normalization(level)),
            alpha=opacity,
            linewidths=0.0,
            shade=True,
            lightsource=LightSource(azdeg=70, altdeg=75),
        )
        surface.set_edgecolor("none")
        axis.add_collection3d(surface)
    figure.canvas.draw()
    scene = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(figure)
    rows, columns = np.nonzero(np.any(scene < 254, axis=2))
    crop = [int(columns.min()) - 2, int(rows.min()) - 2, int(columns.max()) + 3, int(rows.max()) + 3]
    scene = scene[crop[1] : crop[3], crop[0] : crop[2]]
    scene_width, scene_height = scene.shape[1] / 600, scene.shape[0] / 600
    padding, gap, bar_width, labels = 0.035, 0.12, 0.075, 0.30
    width = 2 * padding + scene_width + gap + bar_width + labels
    height = scene_height + 2 * padding
    figure = plt.figure(figsize=(width, height))
    canvas = figure.add_axes([padding / width, padding / height, scene_width / width, scene_height / height])
    canvas.imshow(scene, interpolation="none")
    canvas.set_axis_off()
    color_axis = figure.add_axes(
        [
            (padding + scene_width + gap) / width,
            (padding + 0.20 * scene_height) / height,
            bar_width / width,
            0.60 * scene_height / height,
        ]
    )
    colorbar = figure.colorbar(ScalarMappable(norm=normalization, cmap=cmap), cax=color_axis)
    colorbar.set_ticks([0.1, 0.2, 0.5, 1.0], labels=["0.1", "0.2", "0.5", "1"])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=11, direction="out", width=0.7)
    colorbar.outline.set_linewidth(0.7)
    colorbar.ax.set_title(r"$\rho$", fontsize=13, pad=6)
    figure.savefig(target, dpi=600, pad_inches=0)
    plt.close(figure)

def plot(output, source):
    """Write the selected adaptive mesh and density PDFs from saved field data."""
    apply_style()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(source) as data:
        draw_mesh(data["cells_q12"], output / "adaptive_mesh.pdf")
        draw_density(data, output / "density_3d.pdf")

def main():
    """Extract the fields or draw the mesh and density figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "plot", "all"))
    stage = parser.parse_args().stage
    if stage in ("extract", "all"):
        from Example4.plotting.field_data import extract

        extract()
    if stage in ("plot", "all"):
        plot(PROJECT / "figures", PROJECT / "result" / "visualization.npz")

if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT.parent))
    main()
