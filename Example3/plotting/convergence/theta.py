"""Compare all recorded marking fractions at the same polynomial degree."""

from fractions import Fraction

from Example3.plotting.common.data import values
from Example3.plotting.common.style import COLORS, MARKERS, decorate, panel
from Example3.plotting.convergence.plots import GUIDE_COLORS, energy_ticks, pad_reference_plot, reference_legend, reference_order

def plot_theta(study, output):
    figure, axis = panel()
    for index, tag in enumerate((1, 2, 3)):
        rows = study.case_rows(study.theta, f"p3_theta{tag}")
        axis.loglog(
            values(rows, "DOF_KS"),
            values(rows, "energy_error"),
            color=COLORS[index],
            marker=MARKERS[index],
            label=rf"$\theta={tag / 10:.1f}$",
        )
    rows = study.case_rows(study.theta, "p3_theta3")
    x, y = values(rows, "DOF_KS"), values(rows, "energy_error")
    reference_order(axis, x, Fraction(2), y[-1] / 10, GUIDE_COLORS[0])
    decorate(axis, "Degrees of Freedom", r"$\left|E-E^{\mathrm{DG}}\right|$")
    reference_legend(axis, labelspacing=0.2, borderpad=0.1)
    pad_reference_plot(figure, axis, [], border_pad_pt=6)
    energy_ticks(axis)
    reference_legend(axis, labelspacing=0.368, borderpad=0.1, handlelength=3.381, slope_handle=30.08)
    output.save(figure, "main/convergence/energy_theta.pdf")
