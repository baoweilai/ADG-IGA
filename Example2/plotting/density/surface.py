"Embed the MATLAB density scene with vector labels."

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import Bbox
from scipy.io import loadmat

def plot_density_surface(output, path):
    scene = loadmat(path)["scene"]
    rows, columns = np.nonzero(np.any(scene != 255, axis=2))
    x0, x1 = int(columns.min()), int(columns.max()) + 1
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    figure = plt.figure(figsize=(4.8, 3.0))
    axis = figure.add_axes([x0 / 2880, (1800 - y1) / 1800, (x1 - x0) / 2880, (y1 - y0) / 1800])
    axis.imshow(scene[y0:y1, x0:x1], interpolation="none", resample=False)
    axis.set_axis_off()
    labels = [
        figure.text(x, 0.165, text, fontsize=13, ha="center", va="center") for x, text in ((0.285, "Li"), (0.565, "H"))
    ]
    positions = np.asarray([0.0, 0.3, 1.0])
    control = np.asarray([[210, 231, 188], [68, 126, 164], [16, 136, 157]], dtype=float) / 255
    colors = np.column_stack(
        [np.interp(np.linspace(0, 1, 256), positions, control[:, channel]) for channel in range(3)]
    )
    colorbar_position = [0.70, 0.24, 0.025, 0.55]
    color_axis = figure.add_axes(colorbar_position)
    colorbar = figure.colorbar(
        ScalarMappable(norm=LogNorm(vmin=0.03, vmax=1.0), cmap=ListedColormap(colors)), cax=color_axis
    )
    colorbar.set_ticks([0.03, 0.1, 0.3, 1.0])
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=11, direction="out", width=0.7)
    colorbar.outline.set_linewidth(0.7)
    colorbar.set_label(r"$\rho$", fontsize=13, labelpad=4)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    content_boxes = [axis.get_window_extent(renderer), color_axis.get_tightbbox(renderer)]
    content_boxes.extend(label.get_window_extent(renderer) for label in labels)
    export_box = Bbox.union(content_boxes).transformed(figure.dpi_scale_trans.inverted()).padded(4 / 72)
    export_box = Bbox.from_bounds(export_box.x0, export_box.y0, 230.86 / 72, 152.72 / 72)
    output.save(figure, "main/density/lih_density.pdf", bbox_inches=export_box)
