"Connect the calculated bond energies with PCHIP."

import numpy as np
from scipy.interpolate import PchipInterpolator

from Example2.plotting.common.data import values
from Example2.plotting.common.style import COLORS, decorate, legend, panel

LABEL_PT = 14
LEGEND_PT = 11

def plot_bond(study, output):
    figure, axis = panel()
    measured_energies = values(study.bond, "total_energy")
    for degree in (1, 2, 3):
        rows = sorted((row for row in study.bond if int(row["p"]) == degree), key=lambda row: float(row["bond_bohr"]))
        x, y = values(rows, "bond_bohr"), values(rows, "total_energy")
        # Evaluate the PCHIP connector through the calculated nodes.
        grid = np.unique(np.concatenate((np.linspace(x[0], x[-1], 1500), x)))
        axis.plot(grid, PchipInterpolator(x, y)(grid), color=COLORS[degree - 1], label=rf"$p={degree}$")
    decorate(axis, "Li-H distance (bohr)", "Total energy (Ha)")
    span = float(measured_energies.max() - measured_energies.min())
    axis.set_ylim(float(measured_energies.min()) - 0.12 * span, float(measured_energies.max()) + 0.65 * span)
    legend(axis)
    axis.xaxis.label.set_fontsize(LABEL_PT)
    axis.yaxis.label.set_fontsize(LABEL_PT)
    for text in axis.get_legend().get_texts():
        text.set_fontsize(LEGEND_PT)
    output.save(figure, "main/bond/energy_bond.pdf")
