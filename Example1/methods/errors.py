"""Measure broken H1 errors against one common finite reference."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "DG-IGA"), str(ROOT)]
import bootstrap
from compare import load_field, paper_error
from IGA.dg_reference import reference_error as adaptive_reference_error, volume_tree
from thb_iga_optimized.dg_error import ReferenceEvaluator
from iga_common.results import read_history

ERROR_KEYS = ("l2_error", "gradient_error")
METHODS = ("iga", "adg", "ieti", "thb", "fixed_dg")

def save(path, document):
    """Write the computed error points."""

    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)

def cases(configuration, base, method):
    """Read degrees, levels and elapsed times for one method."""

    for degree, settings in configuration[method].items():
        degree = int(degree)
        directory = (base / settings["directory"]).resolve()
        if method == "ieti":
            scalar = directory / "results.json"
            rows = json.loads(scalar.read_text(encoding="utf8"))
        elif method in ("thb", "adg"):
            scalar = directory / ("results.csv" if method == "thb" else "history.csv")
            rows = read_history(scalar)
        if method in ("ieti", "adg", "thb"):
            level_key = "iter" if method == "thb" else "level"
            rows_by_level = {}
            for row in rows:
                rows_by_level.setdefault(int(row[level_key]), row)
        for level in range(1, settings["levels"] + 1):
            if method in ("iga", "fixed_dg"):
                point = directory / f"q{level:02}"
                scalar = point / "result.json"
                row = json.loads(scalar.read_text(encoding="utf8"))
                field = point / "field.pkl"
                dofs, seconds = row["dofs"], row["compute_seconds"]
            elif method == "ieti":
                row = rows_by_level[level]
                field = directory / f"q{level:02}.pkl"
                dofs, seconds = row["dofs"], row["cumulative_compute_seconds"]
            elif method == "adg":
                row = rows_by_level[level]
                field = directory / "fields" / f"p{degree}_q{level}.pkl"
                dofs = int(row["dofs"])
                seconds = sum(float(item["elapsed_seconds"]) for item in rows if int(item["level"]) <= level)
            else:
                row = rows_by_level[level]
                field = directory / f"field_q{level:02d}.pkl"
                dofs, seconds = int(row["Ndof"]), float(row["time_cumulative_s"])
            yield {
                "degree": degree,
                "level": level,
                "dofs": dofs,
                "T_s": seconds,
                "field": field,
            }

def main():
    "Integrate broken H1 errors from saved fields."

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "errors.json")
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    configuration = json.loads(args.config.read_text(encoding="utf8"))
    base = args.config.resolve().parent
    metadata_path = (base / configuration["reference_metadata"]).resolve()
    metadata = json.loads(metadata_path.read_text(encoding="utf8"))
    reference_record = metadata["reference"]
    reference_path = (metadata_path.parent / reference_record["field"]).resolve()
    reference = load_field(reference_path)
    output = (base / configuration["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for method in (
        name for name in METHODS if name in configuration and (args.method is None or name == args.method)
    ):
        target = output / f"{method}.json"
        document = {
            'records': [],
        }
        evaluator = ReferenceEvaluator(reference, configuration["initial_breaks"]) if method == "thb" else None
        adaptive_reference = (
            volume_tree(reference, configuration["initial_breaks"])
            if method == "adg"
            else None
        )
        for case in cases(configuration, base, method):
            solution = load_field(case["field"])
            if method == "thb":
                errors = evaluator.evaluate(solution)
            elif method == "adg":
                errors = adaptive_reference_error(
                    solution, configuration["initial_breaks"], adaptive_reference
                )
            else:
                errors = paper_error(solution, reference)
            record = {key: case[key] for key in ("degree", "level", "dofs", "T_s")}
            record.update({key: errors[key] for key in ERROR_KEYS})
            document["records"].append(record)
            del solution
        save(target, document)
        del evaluator

if __name__ == "__main__":
    main()
