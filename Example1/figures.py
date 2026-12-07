"""Plot the atom convergence, method comparison and matrix panels."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from iga_common.figure_style import export_pdf
from iga_common.plotting import full_h1_error, save
from iga_common.results import read_history

def convergence(data, output):
    """Draw eigenvalue, estimator and work-precision curves."""
    from Example1.plotting import eigenvalue, estimator
    from Example1.scripts import work_precision

    eigenvalue.apply_style()
    rows = read_history(data / "points.csv", encoding="utf-8-sig")
    points = [
        {"p": int(row["degree"]), "Q": int(row["level"]),
         "Ndof": int(row["dofs"]), "lambda_1": float(row["eigenvalue"])}
        for row in rows
    ]
    points.sort(key=lambda point: (point["p"], point["Q"]))
    reference = min(point["lambda_1"] for point in points)
    for point in points:
        point["error"] = abs(point["lambda_1"] - reference)
    figure = eigenvalue.make_figure(points)
    export_pdf(figure, output / "energy.pdf")
    plt.close(figure)
    estimator_points = estimator.read_points(rows)
    errors = {(int(row["degree"]), int(row["level"])): full_h1_error(row) for row in rows}
    estimator.apply_style()
    for degree in range(1, 6):
        points = sorted((row for row in estimator_points if row["p"] == degree), key=lambda row: row["Q"])
        figure = estimator.make_figure(points, degree)
        figure.axes[0].lines[1].set_ydata(
            [errors[degree, row["Q"]] for row in points if row["dg_error"] > 0]
        )
        save(figure, output / f"estimator_dg_p{degree}.pdf")

    figure = work_precision.plot_work_precision(work_precision.read_points(rows))
    save(figure, output / "work_precision.pdf")

def comparison(data, output):
    """Draw the saved method-comparison curves."""
    from Example1.plotting import eigenvalue, method_comparison

    eigenvalue.apply_style()
    for degree in (2, 3, 4):
        series = method_comparison.read_comparison(data, degree)
        for coordinate, label, suffix in (
            ("dofs", "Degrees of Freedom", "dofs"),
            ("cumulative_time", "Cumulative time (s)", "time"),
        ):
            figure = method_comparison.plot_comparison(series, coordinate, label)
            save(figure, output / f"comparison_{suffix}_p{degree}.pdf")

def matrices(data, output):
    """Draw the four selected Hamiltonian magnitude panels."""
    from Example1.scripts.plot_matrix_magnitudes import plot

    plot(data / "matrix", output)

def main():
    """Draw the selected atom panels from saved data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "result")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--group", choices=("all", "convergence", "comparison", "matrices"), default="all")
    args = parser.parse_args()
    if args.group in ("all", "convergence"):
        convergence(args.data, args.output)
    if args.group in ("all", "comparison"):
        comparison(args.data, args.output)
    if args.group in ("all", "matrices"):
        matrices(args.data, args.output)

if __name__ == "__main__":
    main()
