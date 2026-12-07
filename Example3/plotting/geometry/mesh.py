"""Draw local square views of the saved Q16 KS molecular-plane meshes."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def plot_mesh(study, output):
    for key, suffix, plane in (("slice_plus", "y_z", "y=z"), ("slice_minus", "y_minus_z", "y=-z")):
        rectangles = study.field[key]
        corners = np.stack(
            [rectangles[:, [0, 2]], rectangles[:, [1, 2]], rectangles[:, [1, 3]], rectangles[:, [0, 3]]], axis=1
        )
        edges = np.stack([corners, np.roll(corners, -1, axis=1)], axis=2).reshape(-1, 2, 2)
        domain = np.asarray([-3.5, 3.5, -3.5, 3.5])
        lower, upper = domain[[0, 2]], domain[[1, 3]]
        minimum, maximum = edges.min(axis=1), edges.max(axis=1)
        visible = np.all(maximum >= lower, axis=1) & np.all(minimum <= upper, axis=1)
        clipped = np.clip(edges[visible], lower, upper)
        clipped = clipped[np.any(clipped[:, 0] != clipped[:, 1], axis=1)]
        figure = plt.figure(figsize=(3.0, 3.0))
        position = [0.015, 0.015, 0.97, 0.97]
        axis = figure.add_axes(position)
        axis.add_collection(LineCollection(clipped, colors="#3C405B", linewidths=0.45))
        axis.set_xlim(domain[:2])
        axis.set_ylim(domain[2:])
        axis.set_aspect("equal")
        axis.set_axis_off()
        output.save(figure, f"main/mesh/mesh_{suffix}.pdf")
