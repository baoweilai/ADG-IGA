"""Shared PDF export and plotting operations."""

from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np

from iga_common.figure_style import AXIS_LABEL_PT, LEGEND_PT, export_pdf

def full_h1_error(row):
    """Combine the saved L2, broken-gradient and penalty-jump components."""
    return float(np.sqrt(sum(float(row[key]) ** 2 for key in ("l2_error", "gradient_error", "penalty_error"))))

def save(figure, destination):
    """Set the label sizes and export the PDF."""
    for axis in figure.axes:
        axis.xaxis.label.set_fontsize(AXIS_LABEL_PT)
        axis.yaxis.label.set_fontsize(AXIS_LABEL_PT)
        legend = axis.get_legend()
        if legend is not None:
            for label in legend.get_texts():
                label.set_fontsize(LEGEND_PT)
    export_pdf(figure, destination, metadata={"Title": ""})
    plt.close(figure)

def matlab_command(folder, expression):
    """Run MATLAB with the selected plotting function and output path."""
    directory = str(folder).replace("'", "''")
    subprocess.run(["matlab", "-batch", f"addpath('{directory}'); {expression};"], check=True)

def matlab_path(path):
    """Quote a filesystem path as one MATLAB string literal."""
    return "'" + str(path).replace("'", "''") + "'"

class FinalOutput:
    """Map the existing panel functions to their manuscript filenames."""

    def __init__(self, root, names):
        self.root = root
        self.names = names

    def save(self, figure, filename, bbox_inches=None):
        name = Path(filename).name
        name = self.names.get(name, name)
        export_pdf(
            figure,
            self.root / name,
            dpi=600,
            bbox_inches=bbox_inches,
            pad_inches=0,
            metadata={'Title': ''},
        )
        plt.close(figure)
