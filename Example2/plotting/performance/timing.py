"""Plot the five adaptive step times."""

from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np

from Example2.plotting.common.data import STAGES, degree_rows, values
from Example2.plotting.common.style import STAGE_COLORS, decorate, panel

def plot_timing(study, output):
    for degree in (1, 2, 3):
        rows = degree_rows(study.timing, degree)[-5:]
        figure, axis = panel()
        iterations = values(rows, "Q")
        bottom = np.zeros(iterations.size)
        for index, (label, key) in enumerate(STAGES):
            measured = values(rows, key)
            axis.bar(
                iterations,
                measured,
                bottom=bottom,
                width=0.50,
                color=STAGE_COLORS[index],
                edgecolor="none",
                label=label,
            )
            bottom += measured
        decorate(axis, "Adaptive iteration number", "Time (s)")
        axis.set_xticks(iterations)
        axis.set_xlim(iterations[0] - 0.5, iterations[-1] + 0.5)
        axis.set_yscale("linear")
        maximum = float(bottom.max())
        ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, maximum)
        tick_step = float(ticks[1] - ticks[0])
        upper = float((np.floor(maximum / tick_step) + 1) * tick_step)
        if degree == 2:
            upper += tick_step
        major_ticks = np.arange(upper + tick_step / 2, step=tick_step)
        axis.yaxis.set_major_locator(FixedLocator(major_ticks))
        axis.set_ylim(0.0, upper)
        axis.legend(
            loc="upper left", fontsize=10, frameon=False, handlelength=1.6, handletextpad=0.5, borderaxespad=0.5
        )
        output.save(figure, f"main/timing/timing_p{degree}.pdf")
