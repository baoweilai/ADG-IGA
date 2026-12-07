"""Extract the recorded methane density isosurfaces at native grid resolution."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LightSource, LogNorm
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

def plot_density_surface(study, output):
    levels = np.asarray([0.10, 0.20, 0.30, 1.00])
    opacities = np.asarray([0.08, 0.20, 0.55, 0.95])
    ramp = np.asarray([[210, 231, 188], [68, 126, 164], [16, 136, 157]]) / 255.0
    cmap = LinearSegmentedColormap.from_list("MethaneDensity", list(zip([0.0, 0.3, 1.0], ramp)))
    normalization = LogNorm(vmin=levels[0], vmax=levels[-1])
    x, y, z = study.density_axes
    spacing = tuple(float(axis[1] - axis[0]) for axis in (y, x, z))
    figure = plt.figure(figsize=(4.8, 3.0), dpi=600)
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
    axis.set_proj_type("ortho")
    axis.view_init(elev=75, azim=20)
    axis.set_box_aspect((1.0, 1.0, 1.0), zoom=1.35)
    axis.set_xlim(-2.6, 2.6)
    axis.set_ylim(-2.6, 2.6)
    axis.set_zlim(-2.6, 2.6)
    axis.set_axis_off()
    for level, opacity in zip(levels, opacities):
        vertices, faces, _, _ = marching_cubes(
            study.field["rho"], level=float(level), spacing=spacing, allow_degenerate=False
        )
        vertices = vertices[:, [1, 0, 2]] + np.asarray([x[0], y[0], z[0]])
        surface = Poly3DCollection(
            vertices[faces],
            facecolors=cmap(normalization(level)),
            alpha=float(opacity),
            linewidths=0.0,
            shade=True,
            lightsource=LightSource(azdeg=70, altdeg=75),
        )
        surface.set_edgecolor("none")
        axis.add_collection3d(surface)
    figure.canvas.draw()
    scene = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(figure)
    occupied = np.any(scene < 254, axis=2)
    rows, columns = np.nonzero(occupied)
    padding_pixels = 2
    crop = [
        max(0, int(columns.min()) - padding_pixels),
        max(0, int(rows.min()) - padding_pixels),
        min(scene.shape[1], int(columns.max()) + padding_pixels + 1),
        min(scene.shape[0], int(rows.max()) + padding_pixels + 1),
    ]
    scene = scene[crop[1] : crop[3], crop[0] : crop[2]]
    scene_width, scene_height = scene.shape[1] / 600, scene.shape[0] / 600
    outer_pad, map_gap, map_width, label_room = 0.045, 0.10, 0.075, 0.28
    width = 2 * outer_pad + scene_width + map_gap + map_width + label_room
    height = scene_height + 2 * outer_pad
    figure = plt.figure(figsize=(width, height))
    canvas = figure.add_axes([outer_pad / width, outer_pad / height, scene_width / width, scene_height / height])
    canvas.imshow(scene, interpolation="none")
    canvas.set_axis_off()
    color_axis = figure.add_axes(
        [
            (outer_pad + scene_width + map_gap) / width,
            (outer_pad + 0.18 * scene_height) / height,
            map_width / width,
            0.64 * scene_height / height,
        ]
    )
    colorbar = figure.colorbar(ScalarMappable(norm=normalization, cmap=cmap), cax=color_axis)
    colorbar.set_ticks([0.1, 0.2, 0.5, 1.0], labels=["0.1", "0.2", "0.5", "1"])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=11, direction="out", width=0.7)
    colorbar.outline.set_linewidth(0.7)
    colorbar.ax.set_title(r"$\rho$", fontsize=13, pad=6)
    output.save(figure, "main/density/density_3d.pdf")
