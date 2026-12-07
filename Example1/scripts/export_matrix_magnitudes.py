"""Bin physical Hamiltonian magnitudes from the saved p=4 comparison meshes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys

import numpy as np


def bin_magnitudes(matrix, size, pixels, column_offset=0):
    """Keep the maximum entry magnitude in each display pixel."""
    matrix = matrix.tocsc()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    image = np.zeros((pixels, pixels))
    for first in range(0, matrix.shape[1], 512):
        stop = min(first + 512, matrix.shape[1])
        selected = slice(matrix.indptr[first], matrix.indptr[stop])
        columns = np.repeat(np.arange(first, stop) + column_offset, np.diff(matrix.indptr[first:stop + 1]))
        rows = matrix.indices[selected].astype(np.int64)
        np.maximum.at(image, (rows * pixels // size, columns * pixels // size), np.abs(matrix.data[selected]))
    return image, matrix.nnz


def fixed_dg_columns(space, config, interface, size, pixels):
    """Assemble one patch's columns, including its interface entries."""
    from scipy.sparse import csc_matrix
    from IGA.assembly import add_coulomb, patch_tensor_operators

    volume, _ = patch_tensor_operators(space, config)
    add_coulomb(volume, space, config, {})
    first, stop = space.offset, space.offset + space.size
    columns = csc_matrix((volume.data, volume.indices + first, volume.indptr), shape=(size, space.size))
    return bin_magnitudes(columns + interface[:, first:stop], size, pixels, first)


def fixed_dg(patches, config, pixels):
    """Accumulate the fixed DG matrix without materializing all columns at once."""
    from IGA.assembly import assemble_interfaces
    from IGA.mesh import free_spaces

    config = replace(config, preconditioner_shift=0.0)
    spaces = free_spaces(patches, config.domain)
    size = sum(space.size for space in spaces)
    interface, _, _ = assemble_interfaces(spaces, config, size)
    image = np.zeros((pixels, pixels))
    nonzeros = 0
    for space in spaces:
        block, count = fixed_dg_columns(space, config, interface, size, pixels)
        np.maximum(image, block, out=image)
        nonzeros += count
    return image, size, nonzeros


def thb(source, pixels):
    """Reassemble K+V on the saved THB hierarchy."""
    from thb_iga_optimized.assembly import AssemblyBackend
    from thb_iga_optimized.hierarchy import Space

    with source.open("rb") as stream:
        state = pickle.load(stream)
    space = Space.from_dict(state["space"])
    free = state["free_ids"]
    kinetic, potential, _ = AssemblyBackend(state["configuration"]).assemble(space)
    matrix = kinetic[free, :][:, free] + potential[free, :][:, free]
    size = len(free)
    image, nonzeros = bin_magnitudes(matrix, size, pixels)
    return image, size, nonzeros


def extract(case, settings, root):
    """Evaluate the operator of the same mesh used in the sparsity figure."""
    source = root / case["source"]
    pixels = settings["pixels"]
    method = case["id"]
    if method == "thb_iga":
        return thb(source, pixels)

    from atom_adaptive.configuration.model import build_atom_config

    with source.open("rb") as stream:
        patches = pickle.load(stream)["patches"]
    config = build_atom_config(settings["degree"])
    if method == "dg_iga":
        return fixed_dg(patches, config, pixels)
    if method == "multiresolution_iga":
        sys.path.insert(0, str(root / "DG-IGA"))
        from operators import assemble

        matrix = assemble(patches, config).hamiltonian
    else:
        from atom_adaptive.discretization.assembly import assemble_static_operators

        static = assemble_static_operators(patches, config, {}, {}, {}, {}, {}, {})
        free = static.free_dofs
        matrix = (static.kinetic + static.external)[free][:, free]
    size = matrix.shape[0]
    image, nonzeros = bin_magnitudes(matrix, size, pixels)
    return image, size, nonzeros


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "result" / "matrix")
    parser.add_argument("--case", required=True, choices=("dg_iga", "multiresolution_iga", "thb_iga", "adg_iga"))
    args = parser.parse_args()
    root = args.comparison_root.resolve()
    sys.path[:0] = [str(root / "DG-IGA-ADG/src"), str(root)]
    settings = json.loads(Path(__file__).with_name("matrix_cases.json").read_text(encoding="utf-8"))
    case = next(item for item in settings["cases"] if item["id"] == args.case)
    image, size, nonzeros = extract(case, settings, root)
    if size != case["Ndof"]:
        raise ValueError(f"{args.case}: {size} free DoFs, expected {case['Ndof']}")
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / f"{args.case}.npz", magnitude=image, Ndof=size, nnz=nonzeros,
        degree=settings["degree"], level=case["level"],
    )
    print(f"{args.case}: {size} free DoFs, {nonzeros} nonzeros", flush=True)


if __name__ == "__main__":
    main()
