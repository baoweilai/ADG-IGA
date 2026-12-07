"""Plot the estimator and DG eigenfunction error separately for each degree."""

from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np
from Example1.plotting.eigenvalue import apply_style as apply_style

ESTIMATOR_COLOR = "#DF7A5E"
ERROR_COLOR = "#3C405B"
REFERENCE_COLOR = "#219EBC"
EXCLUDED_ESTIMATOR_POINTS = {(5, 11)}

def read_points(rows):
    """Select estimator values from the convergence rows."""
    return [
        {
            "p": int(row["degree"]),
            "Q": int(row["level"]),
            "Ndof": int(row["dofs"]),
            "dg_error": float(row["dg_error"]),
            "estimator": float(row["estimator"]),
        }
        for row in rows
    ]


def reference_order(dofs, positive_dofs, errors, degree):
    """Place the nominal slope below the measured positive DG errors."""
    order = Fraction(degree, 3)
    x = np.geomspace(dofs[0], dofs[-1], 200)
    if degree == 1:
        y = errors[0] / 6 * (x / positive_dofs[0]) ** (-float(order))
    elif degree == 2:
        y = errors[0] / 4 * (x / positive_dofs[0]) ** (-float(order))
    else:
        y = errors[-1] / 10 * (x / positive_dofs[-1]) ** (-float(order))
    return x, y, order

def make_figure(rows, degree):
    """Compare the selected estimator points with positive DG errors."""
    dofs = np.array([row["Ndof"] for row in rows])
    estimates = np.array([row["estimator"] for row in rows])
    errors = np.array([row["dg_error"] for row in rows])
    positive = errors > 0
    visible = np.array([(degree, row["Q"]) not in EXCLUDED_ESTIMATOR_POINTS for row in rows])
    displayed_dofs = dofs[visible | positive]
    x, guide, order = reference_order(displayed_dofs, dofs[positive], errors[positive], degree)
    figure, axis = plt.subplots(figsize=(4.8, 3.0))
    axis.loglog(dofs[visible], estimates[visible], color=ESTIMATOR_COLOR, marker="o", label=r"$\eta_{tot}$", zorder=3)
    axis.loglog(
        dofs[positive],
        errors[positive],
        color=ERROR_COLOR,
        marker="s",
        label=r"$\|u_1-{u_1}^{\mathrm{DG}}\|_{\mathrm{DG}}$",
        zorder=3,
    )
    axis.loglog(
        x, guide, color=REFERENCE_COLOR, linestyle="--", marker="none", label=rf"$\mathrm{{Slope}}=-{order}$", zorder=1
    )
    axis.set_xlabel("Degrees of Freedom", labelpad=8)
    axis.set_ylabel("Error", labelpad=8)
    span = np.log10(displayed_dofs[-1] / displayed_dofs[0])
    left = displayed_dofs[0] / 10 ** (0.05 * span)
    right = displayed_dofs[-1] * 10 ** (0.05 * span)
    axis.set_xlim(left, right)
    values = np.concatenate((estimates[visible], errors[positive], guide))
    axis.set_ylim(values.min() / 3, values.max() * 1.8)
    for coordinate, limits in ((axis.xaxis, axis.get_xlim()), (axis.yaxis, axis.get_ylim())):
        lower, upper = np.log10(limits)
        coordinate.set_major_locator(FixedLocator(10.0 ** np.arange(np.ceil(lower), np.floor(upper) + 1)))
        coordinate.set_major_formatter(LogFormatterMathtext())
        coordinate.set_minor_locator(NullLocator())
    axis.tick_params(direction="out", width=1.0, length=4, top=False, right=False)
    axis.grid(False, which="both")
    axis.legend(
        loc="lower left", borderaxespad=0.3, handlelength=2.2, handletextpad=0.5, labelspacing=0.2, borderpad=0.1
    )
    axis.set_position([0.172, 0.233, 0.8025, 0.726])
    return figure
