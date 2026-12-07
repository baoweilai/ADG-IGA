"""Exact sampled z=0 slice of the saved p=3 Q16 occupied density."""

import numpy as np
from matplotlib.colors import LogNorm
from scipy.io import loadmat

from Example2.plotting.common.style import decorate, panel

def plot_density_plane(study, output):
    source = "visualization/lih_density.mat"
    data = loadmat(study.root / source)
    x, y, z = (data[key].reshape(-1) for key in ("x", "y", "z"))
    rho = data["rho"]
    indices = np.flatnonzero(z == 0.0)
    density = rho[:, :, indices[0]]
    positive = density[density > 0.0]
    figure, axis = panel()
    axis.set_position([0.14, 0.20, 0.59, 0.72])
    artist = axis.pcolormesh(
        x,
        y,
        np.ma.masked_equal(density, 0.0),
        shading="nearest",
        cmap="viridis",
        rasterized=True,
        norm=LogNorm(vmin=float(positive.min()), vmax=float(positive.max())),
    )
    decorate(axis, r"$x$ (bohr)", r"$y$ (bohr)")
    color_axis = figure.add_axes([0.79, 0.20, 0.025, 0.72])
    colorbar = figure.colorbar(artist, cax=color_axis)
    exponents = np.arange(int(np.ceil(np.log10(positive.min()))), int(np.floor(np.log10(positive.max()))) + 1)
    exponents = exponents[exponents % 2 != 0]
    colorbar.set_ticks(10.0**exponents)
    colorbar.set_label(r"Density (electrons/bohr$^3$)", fontsize=13, labelpad=6)
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=11, direction="out")
    output.save(figure, "supplementary/density/density_z0.pdf")
