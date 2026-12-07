"""Run the LiH calculations for the paper."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT.parent), str(PROJECT / "src")]

from iga_common.results import read_history, write_table

SPEC = json.loads((PROJECT / "study.json").read_text(encoding="utf-8"))
DEGREES = (1, 2, 3)

def build_config(degree, theta, iterations, bond=None):
    "Build the molecular model and SCF accuracy settings."
    from lih_adaptive.configuration import build_lih_config

    config = build_lih_config(
        SPEC["bond_bohr"] if bond is None else bond,
        half_extent=SPEC["half_extent"],
        root_elements_per_axis=SPEC["root_elements_per_axis"],
        degree=degree,
        ks_marking_theta=theta,
        hartree_marking_theta=theta,
    )
    return replace(
        config,
        maximum_adaptive_iterations=iterations,
        reported_adaptive_iterations=min(SPEC["main_iterations"], iterations),
        hartree_initial_refinement_levels=SPEC["hartree_initial_refinement_levels"],
        penalty_constant=SPEC["penalty_constant"],
    )

def cases():
    "List the main and theta-comparison trajectories."
    return {
        f"p{p}_theta{int(round(theta * 10))}": build_config(p, theta, iterations)
        for p, theta, iterations in SPEC["cases"]
    }

def bonds():
    """List the eight fixed geometries per degree, sharing the main geometry."""
    return [
        (int(p), value)
        for p, values in SPEC["bond_geometries_bohr"].items()
        for value in values
        if abs(value - SPEC["bond_bohr"]) > 1e-12
    ]

class FieldRecorder:
    """Save the fields used by the errors and mesh figures."""

    def __init__(self, levels):
        self.levels = levels

    def save_fields(self, output, result, config):
        state = result.state
        if state.iteration not in self.levels:
            return

        import h5py
        from lih_adaptive.persistence.storage import _write_patches
        target = output / "fields" / f"q{state.iteration:02d}.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp.h5")
        with h5py.File(temporary, "w") as handle:
            handle.attrs["contract_json"] = json.dumps({"domain": config.domain.tolist()}, allow_nan=False)
            group = handle.create_group("state")
            group.attrs["iteration"] = state.iteration
            group.create_dataset("orbitals", data=state.orbitals, compression="gzip", compression_opts=1)
            _write_patches(group.create_group("ks_patches"), state.ks_patches)
            group.create_dataset(
                "hartree_coefficients", data=state.hartree_coefficients, compression="gzip", compression_opts=1
            )
            _write_patches(group.create_group("hartree_patches"), state.hartree_patches)
            values = {key: result.history[-1][key] for key in ("total_energy", "ks_estimator")}
            handle.create_dataset("history_json", data=json.dumps([values], allow_nan=False).encode())
        temporary.replace(target)

def compute(directory, config, retain_fields=True):
    "Run the configured calculation."
    from lih_adaptive.persistence.storage import OutputDirectoryLock
    from lih_adaptive.workflows.adaptive import run_calculation

    if config.p == 5:
        levels = (SPEC["density_iteration"], SPEC["reference_iterations"])
    else:
        levels = range(1, SPEC["main_iterations"] + 1)
    recorder = FieldRecorder(levels)
    with OutputDirectoryLock(directory):
        run_calculation(
            directory,
            config,
            iteration_observer=recorder.save_fields if retain_fields else None,
        )

def run_main(output, index):
    name, config = list(cases().items())[index]
    compute(output / "calculations" / name, config)

def bond_record(degree, bond, row):
    """Collect the total energy at one bond length."""
    return {
        'p': degree,
        'bond_bohr': bond,
        'total_energy': float(row['total_energy']),
    }

def run_bond(output, index):
    degree, bond = bonds()[index]
    iterations = SPEC["bond_iterations"][str(degree)]
    config = build_config(degree, 0.3, iterations, bond=bond)
    directory = output / "scan" / f"point_{index:03d}"
    compute(directory, config, False)

def timing_records(output):
    """Save the five measured stage durations."""
    records = []
    for degree in DEGREES:
        case = f"p{degree}_theta3"
        history = read_history(output / "calculations" / case / "adaptive_history.csv")
        for row in history[:SPEC["main_iterations"]][-5:]:
            groups = {
                "assembly_seconds": (
                    "static_seconds",
                    "quadrature_cache_seconds",
                    "hartree_build_seconds",
                    "coupling_build_seconds",
                ),
                "solve_seconds": ("ks_projection_seconds", "hartree_projection_seconds", "scf_seconds"),
                "estimate_seconds": ("ks_estimator_seconds", "hartree_estimator_seconds"),
                "mark_seconds": ("marking_seconds",),
                "refine_seconds": ("refinement_seconds",),
            }
            stages = {key: sum(float(row[name]) for name in names) for key, names in groups.items()}
            records.append(
                {
                    "case": case,
                    "p": degree,
                    "Q": int(row["iteration"]),
                    **stages,
                }
            )
    return records

def run_errors(output, degree):
    """Compare one degree's fifteen levels with the finite reference on common cells."""
    from Example2.scripts.orbital_errors import compare_fields, load_field, prepare_reference

    configs = cases()
    reference_config = configs[SPEC["reference_case"]]
    reference_path = (
        output / "calculations" / SPEC["reference_case"] / "fields" / f"q{SPEC['reference_iterations']:02d}.h5"
    )
    reference = prepare_reference(load_field(reference_path), reference_config.root_cuts)
    case = f"p{degree}_theta3"
    config = configs[case]
    records = []
    for q in range(1, SPEC["main_iterations"] + 1):
        current_path = output / "calculations" / case / "fields" / f"q{q:02d}.h5"
        current = load_field(current_path)
        dg_error, full_dg_error = compare_fields(current, reference, config.penalty_constant)
        row = current.history
        record = {
            'case': case,
            'p': degree,
            'Q': q,
            'DOF_KS': current.coefficients.shape[0],
            'total_energy': float(row['total_energy']),
            'energy_error': abs(float(row['total_energy']) - float(reference.history['total_energy'])),
            'eta_occupied': float(row['ks_estimator']),
            'occupied_combined_dg': dg_error,
            'occupied_full_dg': full_dg_error,
        }
        records.append(record)
    write_table(output / "errors" / f"p{degree}.csv", records)

def finish_main(output):
    """Aggregate convergence, timing and marking-parameter data."""
    rows = [row for p in DEGREES for row in read_history(output / "errors" / f"p{p}.csv")]
    write_table(output / "convergence.csv", rows)
    write_table(output / "timing.csv", timing_records(output))

def finish_bond(output):
    """Aggregate bond energies at the prescribed adaptive levels."""
    rows = []
    for index, (degree, bond) in enumerate(bonds()):
        history = read_history(output / "scan" / f"point_{index:03d}" / "adaptive_history.csv")
        rows.append(bond_record(degree, bond, history[SPEC["bond_iterations"][str(degree)] - 1]))
    for p in (1, 2, 3):
        history = read_history(output / "calculations" / f"p{p}_theta3" / "adaptive_history.csv")
        rows.append(bond_record(p, SPEC["bond_bohr"], history[SPEC["bond_iterations"][str(p)] - 1]))
    rows.sort(key=lambda row: (row["p"], row["bond_bohr"]))
    write_table(output / "energy_bond.csv", rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "main",
            "bond",
            "errors",
            "visualization",
            "finish-main",
            "finish-bond",
        ),
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=PROJECT / "result")
    args = parser.parse_args()

    if args.stage == "main":
        run_main(args.output, args.index)
    elif args.stage == "bond":
        run_bond(args.output, args.index)
    elif args.stage == "errors":
        run_errors(args.output, args.index + 1)
    elif args.stage == "visualization":
        from Example2.scripts.visualization import export_visualization

        export_visualization(args.output, SPEC, cases())
    elif args.stage == "finish-main":
        finish_main(args.output)
    elif args.stage == "finish-bond":
        finish_bond(args.output)

if __name__ == "__main__":
    main()
