"""Plot methane energy and occupied-space errors."""

from fractions import Fraction

from matplotlib.ticker import FixedLocator, LogFormatterSciNotation
import numpy as np

from Example3.plotting.common.data import degree_rows, values
from Example3.plotting.common.style import COLORS, MARKERS, decorate, panel
from iga_common.plotting import save

GUIDE_COLORS = ("#219EBC", "#EF4143", "#7B61A8")

def reference_order(axis, dofs, order, endpoint, color):
    """Draw an unfitted nominal order over the entire measured DOF range."""
    x = np.geomspace(dofs[0], dofs[-1], 200)
    y = endpoint * (x / dofs[-1]) ** (-float(order))
    axis.loglog(x, y, linestyle="--", marker="none", color=color, label=rf"$\mathrm{{Slope}}=-{order}$")

def reference_legend(axis, labelspacing, borderpad, handlelength=1.6, slope_handle=None):
    """Use the requested lower-left, single-column manuscript layout."""
    key = axis.legend(
        loc="lower left",
        fontsize=10,
        frameon=False,
        handlelength=handlelength,
        handletextpad=0.5,
        borderaxespad=0.5,
        labelspacing=labelspacing,
        borderpad=borderpad,
    )
    if slope_handle is not None:
        for line in key.get_lines():
            if line.is_dashed():
                line.set_xdata(np.linspace(0, slope_handle, len(line.get_xdata())))
                line.set_dashes((3.538, 3.538))

def pad_reference_plot(figure, axis, annotations, border_pad_pt):
    """Keep curves clear of borders, endpoint labels and the lower-left legend."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    box = axis.get_window_extent(renderer)
    point = figure.dpi / 72
    gap = border_pad_pt * point
    legend_gap = 12 * point
    marker_radius = max((line.get_markersize() + line.get_markeredgewidth()) / 2 for line in axis.lines) * point
    left_fraction = (gap + marker_radius) / box.width
    lower_x = np.log10(min(np.min(line.get_xdata()) for line in axis.lines))
    upper_x = np.log10(max(np.max(line.get_xdata()) for line in axis.lines))
    span_x = (upper_x - lower_x) / (1 - 2 * left_fraction)
    for annotation in annotations:
        anchor = axis.transData.transform(annotation.xy)[0]
        text_width = annotation.get_window_extent(renderer).x1 - anchor
        right_fraction = (text_width + gap) / box.width
        span_x = max(span_x, (np.log10(annotation.xy[0]) - lower_x) / (1 - left_fraction - right_fraction))
    axis.set_xlim(10 ** (lower_x - left_fraction * span_x), 10 ** (lower_x + (1 - left_fraction) * span_x))
    lower_y = np.log10(min(np.min(line.get_ydata()) for line in axis.lines))
    upper_y = np.log10(max(np.max(line.get_ydata()) for line in axis.lines))
    border_fraction = (gap + marker_radius) / box.height
    span_y = (upper_y - lower_y) / (1 - 2 * border_fraction)
    figure.canvas.draw()
    legend_box = axis.get_legend().get_window_extent(figure.canvas.get_renderer())
    right_log = np.log10(axis.transData.inverted().transform((legend_box.x1 + legend_gap, box.y0))[0])
    left_curve_logs = []
    for line in axis.lines:
        log_x, log_y = np.log10(line.get_xdata()), np.log10(line.get_ydata())
        left_curve_logs.extend(log_y[log_x <= right_log])
        if log_x[0] <= right_log <= log_x[-1]:
            # Interpolate the display-segment geometry.
            left_curve_logs.append(np.interp(right_log, log_x, log_y))
    legend_fraction = (legend_box.y1 + legend_gap - box.y0) / box.height
    span_y = max(span_y, (upper_y - min(left_curve_logs)) / (1 - border_fraction - legend_fraction))
    axis.set_ylim(10 ** (upper_y - (1 - border_fraction) * span_y), 10 ** (upper_y + border_fraction * span_y))

def energy_ticks(axis):
    """Label at most six uniformly spaced powers of ten inside the y limits."""
    lower, upper = np.log10(axis.get_ylim())
    decade_count = int(np.floor(upper) - np.ceil(lower) + 1)
    step = max(1, int(np.ceil(decade_count / 6)))
    first = int(np.ceil(lower / step)) * step
    last = int(np.floor(upper / step)) * step
    axis.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(first, last + 1, step)))

def plot_energy_error(convergence, output, *, extra_dof_tick=None, long_legend=True):
    """Compare measured energy errors with nominal N_KS^(-2p/3) orders."""
    figure, axis = panel()
    annotations = []
    for index, degree in enumerate((1, 2, 3)):
        rows = degree_rows(convergence, degree)
        x, y = values(rows, "DOF_KS"), values(rows, "energy_error")
        axis.loglog(x, y, color=COLORS[index], marker=MARKERS[index])
        annotations.append(
            axis.annotate(
                rf"$p={degree}$",
                (x[-1], y[-1]),
                xytext=(10, 0),
                textcoords="offset points",
                color=COLORS[index],
                va="center",
            )
        )
        order = Fraction(2 * degree, 3)
        scale = {1: 10.0, 2: 0.06 * 10**0.5, 3: 1.0}[degree]
        endpoint = y[-1] / 10 if degree == 3 else scale * y[0] * (x[-1] / x[0]) ** (-float(order))
        offset_decades = -0.75 if degree in (1, 2) else 0.0
        endpoint *= 10**offset_decades
        reference_order(axis, x, order, endpoint, GUIDE_COLORS[index])
    decorate(axis, "Degrees of Freedom", r"$\left|E-E^{\mathrm{DG}}\right|$")
    reference_legend(axis, labelspacing=0.2, borderpad=0.1)
    pad_reference_plot(figure, axis, annotations, border_pad_pt=6)
    energy_ticks(axis)
    if long_legend:
        reference_legend(axis, labelspacing=0.2, borderpad=0.1, handlelength=3.008, slope_handle=30.08)
    if extra_dof_tick is not None:
        axis.xaxis.set_major_locator(FixedLocator(np.union1d(axis.get_xticks(), extra_dof_tick)))
        axis.xaxis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(np.inf, np.inf)))
    output.save(figure, "main/convergence/energy_convergence.pdf")

def plot_occupied_errors(convergence, destination):
    """Show the complete occupied space and nominal N_KS^(-p/3) guides."""
    for degree in (1, 2, 3):
        rows = degree_rows(convergence, degree)
        figure, axis = panel()
        x = values(rows, "DOF_KS")
        dg_error = values(rows, "occupied_combined_dg")
        axis.loglog(x, values(rows, "eta_occupied"), color=COLORS[0], marker=MARKERS[0], label=r"$\eta_{\rm occ}$")
        error_line, = axis.loglog(x, dg_error, color=COLORS[1], marker=MARKERS[1], label=r"$\|U-U_{\rm ref}\|_{\rm DG}$")
        order = Fraction(degree, 3)
        endpoint = (
            0.18 * dg_error[0] * (x[-1] / x[0]) ** (-float(order))
            if degree == 1
            else dg_error[-1] * 10 ** (-0.5 * (degree - 1))
        )
        offset_decades = -0.5 if degree == 1 else 0.0
        endpoint *= 10**offset_decades
        reference_order(axis, x, order, endpoint, GUIDE_COLORS[0])
        decorate(axis, "Degrees of Freedom", "Error")
        reference_legend(axis, labelspacing=0.5, borderpad=0.4)
        pad_reference_plot(figure, axis, [], border_pad_pt=12)
        axis.get_legend().get_texts()[0].set_text(r"$\eta_{tot}$")
        axis.get_legend().get_texts()[1].set_text(r"$\|U-U^{\mathrm{DG}}\|_{\mathrm{DG}}$")
        error_line.set_ydata(values(rows, "occupied_full_dg"))
        save(figure, destination / f"estimator_p{degree}_theta3.pdf")
