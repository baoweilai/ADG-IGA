"""Run the methane calculations for the paper."""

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

def build_config(degree, theta, iterations):
    "Build the molecular model and SCF accuracy settings."
    from methane_adaptive.configuration import build_methane_config

    config = build_methane_config(
        SPEC["bond_bohr"],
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
        preconditioner_eigenvalue_margin=SPEC["ks_preconditioner_eigenvalue_margin"],
        hartree_initial_refinement_levels=SPEC["hartree_initial_refinement_levels"],
    )

def cases():
    "List the main and theta-comparison trajectories."
    return {
        f"p{p}_theta{int(round(theta * 10))}": build_config(p, theta, iterations)
        for p, theta, iterations in SPEC["cases"]
    }

def compute(directory, config):
    "Run the configured calculation."
    from methane_adaptive.persistence.storage import FieldRecorder, OutputDirectoryLock
    from methane_adaptive.workflows.adaptive import run_calculation

    if config.p == 5:
        levels = (SPEC["density_iteration"], SPEC["reference_iterations"])
    elif config.ks_marking_theta == 0.3:
        levels = range(1, SPEC["main_iterations"] + 1)
    else:
        levels = ()
    recorder = FieldRecorder(levels)
    with OutputDirectoryLock(directory):
        run_calculation(
            directory,
            config,
            iteration_observer=recorder.save_fields,
        )

def run_main(output, index):
    name, config = list(cases().items())[index]
    compute(output / "calculations" / name, config)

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
    from Example3.scripts.orbital_errors import compare_fields, load_field, prepare_reference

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
    configs = cases()
    from Example3.scripts.orbital_errors import load_field

    reference = load_field(
        output / "calculations" / SPEC["reference_case"] / "fields" / f"q{SPEC['reference_iterations']:02d}.h5"
    )
    theta_rows = []
    for case, config in configs.items():
        if config.p == 3:
            for row in read_history(output / "calculations" / case / "adaptive_history.csv")[:12]:
                theta_rows.append({
                    "case": case,
                    "theta": config.ks_marking_theta,
                    "Q": int(row["iteration"]),
                    "DOF_KS": int(row["ks_total_dofs"]),
                    "energy_error": abs(float(row["total_energy"]) - float(reference.history["total_energy"])),
                })
    write_table(output / "theta_comparison.csv", theta_rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "main",
            "errors",
            "visualization",
            "finish-main",
        ),
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=PROJECT / "result")
    args = parser.parse_args()

    if args.stage == "main":
        run_main(args.output, args.index)
    elif args.stage == "errors":
        run_errors(args.output, args.index + 1)
    elif args.stage == "visualization":
        from Example3.scripts.visualization import export_visualization

        export_visualization(args.output, SPEC, cases())
    elif args.stage == "finish-main":
        finish_main(args.output)

if __name__ == "__main__":
    main()
