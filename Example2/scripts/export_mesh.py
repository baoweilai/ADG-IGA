"""Export the LiH mesh sections used in the paper."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import savemat

MESHES = (
    (("ks", 3, 9, "mesh_ks_q09"), ("hartree", 3, 5, "mesh_hartree_q05"))
    + tuple(("ks", degree, 10, f"mesh_ks_p{degree}_q10") for degree in (1, 2, 3))
)

def read_mesh(path, space):
    "Read active-cell geometry."
    blocks = []
    with h5py.File(path) as handle:
        state = handle["state"]
        contract = json.loads(handle.attrs["contract_json"])
        patches = state[f"{space}_patches"]
        for index in range(patches.attrs["count"]):
            patch = patches[f"patch_{index:06d}"]
            cells = np.argwhere(patch["active_cells"][:])
            nodes = [patch[f"nodes_{axis}"][:] for axis in range(3)]
            block = np.column_stack([nodes[axis][cells[:, axis, None] + (0, 1)] for axis in range(3)])
            blocks.append(block)
    boxes = np.concatenate(blocks)
    domain = np.asarray(contract["domain"])
    selected = (boxes[:, 4] <= 0) & (boxes[:, 5] > 0)
    rectangles = np.unique(boxes[selected, :4], axis=0)
    return {"domain": domain, "rectangles": rectangles}

def export_meshes(results, output):
    """Save MATLAB plotting data for the mesh sections."""
    output.mkdir(parents=True, exist_ok=True)
    for space, degree, iteration, name in MESHES:
        directory = results / "calculations" / f"p{degree}_theta3"
        data = read_mesh(directory / "fields" / f"q{iteration:02d}.h5", space)
        target = output / f"{name}.mat"
        savemat(target, data, do_compression=True, oned_as="column")

def main():
    """Export mesh data from an existing paper result directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_meshes(args.results, args.output)

if __name__ == "__main__":
    main()
