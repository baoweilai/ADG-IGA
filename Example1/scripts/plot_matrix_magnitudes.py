"""Draw the four p=4 atom matrices with a shared entry-magnitude scale."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatterMathtext, MaxNLocator, ScalarFormatter
import numpy as np

CASES = (
    ("dg_iga", "matrix_dg_iga.pdf"),
    ("multiresolution_iga", "matrix_mr_iga.pdf"),
    ("thb_iga", "matrix_thb_iga.pdf"),
    ("adg_iga", "matrix_adg_iga.pdf"),
)


def draw_panel(axis, image, size):
    """Use the matrix indices and place the origin between the two axes."""
    axis.imshow(image, extent=(0, size, size, 0), origin="upper", interpolation="none")
    for coordinate in (axis.xaxis, axis.yaxis):
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((0, 0))
        coordinate.set_major_formatter(formatter)
        coordinate.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axis.tick_params(direction="out", length=3, width=0.8, pad=3, right=False)
    axis.xaxis.set_ticks_position("top")
    axis.figure.canvas.draw()
    axis.get_xticklabels()[0].set_visible(False)
    origin = axis.get_yticklabels()[0]
    origin.set_visible(False)
    axis.annotate(origin.get_text(), (0, 1), xycoords="axes fraction",
                  xytext=(-9, 9), textcoords="offset points", ha="center", va="center")
    axis.yaxis.get_offset_text().set_visible(False)
    last_tick = max(tick for tick in axis.get_yticks() if tick <= size)
    axis.annotate(axis.yaxis.get_major_formatter().get_offset(), (0, last_tick),
                  xycoords=axis.get_yaxis_transform(), xytext=(-6, -10),
                  textcoords="offset points", ha="right", va="top")


def plot(data, output):
    """Write the four independent manuscript panels with one shared colorbar."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 14,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
    })
    panels = []
    for case, name in CASES:
        with np.load(data / f"{case}.npz") as record:
            panels.append((record["magnitude"], int(record["Ndof"]), name))
    scale = LogNorm(vmin=1e-16, vmax=max(values.max() for values, _, _ in panels), clip=True)
    colors = plt.get_cmap("viridis").with_extremes(bad="white")
    output.mkdir(parents=True, exist_ok=True)
    for values, size, name in panels:
        show_bar = name == "matrix_adg_iga.pdf"
        width = 305.64 if show_bar else 222.84
        figure = plt.figure(figsize=(width / 72, 234 / 72))
        axis = figure.add_axes([37.08 / width, 25.56 / 234, 180 / width, 180 / 234])
        image = colors(scale(np.ma.masked_equal(values, 0)), bytes=True)[:, :, :3]
        draw_panel(axis, image, size)
        if show_bar:
            color_axis = figure.add_axes([234.36 / width, 25.56 / 234, 10.08 / width, 180 / 234])
            bar = figure.colorbar(
                ScalarMappable(norm=scale, cmap=colors), cax=color_axis,
                ticks=(1e-16, 1e-10, 1e-4, 1e2), format=LogFormatterMathtext(),
            )
            bar.ax.minorticks_off()
        figure.savefig(output / name, facecolor="white")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.data, args.output)


if __name__ == "__main__":
    main()
