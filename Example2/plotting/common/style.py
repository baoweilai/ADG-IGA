"""Set fonts, colors and axes for the molecular figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ("#DF7A5E", "#3C405B", "#82B29A")
MARKERS = ("o", "s", "^")
STAGE_COLORS = ("#3C405B", "#DF7A5E", "#82B29A", "#F2CC8E", "#219EBC")
ESTIMATOR_TO_ENERGY_WIDTH = 0.32 / 0.48
ENERGY_HANDLE_LENGTH = 25.6 * ESTIMATOR_TO_ENERGY_WIDTH / 10

def apply_style():
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "STIXGeneral"],
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.8,
            "lines.markersize": 8,
            "lines.markeredgewidth": 1.3,
            "lines.markerfacecolor": "white",
            "legend.fontsize": 10,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "mathtext.fontset": "stix",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "savefig.dpi": 600,
        }
    )

def panel():
    figure, axis = plt.subplots(figsize=(4.8, 3.0))
    axis.set_position([0.17, 0.20, 0.79, 0.72])
    return figure, axis

def decorate(axis, xlabel, ylabel):
    axis.set_xlabel(xlabel, labelpad=8)
    axis.set_ylabel(ylabel, labelpad=8)
    axis.grid(False, which="both")
    axis.minorticks_off()
    axis.tick_params(direction="out", width=1.0, length=4, labelsize=11)
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.margins(x=0.10, y=0.12)

def legend(axis):
    axis.legend(
        loc="upper right",
        fontsize=10,
        frameon=False,
        handlelength=ENERGY_HANDLE_LENGTH,
        handletextpad=0.5,
        columnspacing=0.9,
        borderaxespad=0.5,
    )
