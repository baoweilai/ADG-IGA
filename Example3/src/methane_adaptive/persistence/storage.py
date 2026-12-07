import csv
import json
import os
from pathlib import Path
from typing import Any

import h5py

from iga_common.molecular.storage import (
    AdaptiveState, IterationResult, OutputDirectoryLock, _commit_file, _read_patches, _write_patches,
)

class FieldRecorder:
    """Save the fields used by the errors and density figures."""

    def __init__(self, levels):
        self.levels = levels

    def save_fields(self, output, iteration_result, config):
        state = iteration_result.state
        if state.iteration not in self.levels:
            return
        target = output / "fields" / f"q{state.iteration:02d}.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp.h5")
        with h5py.File(temporary, "w") as handle:
            geometry = {
                "domain": config.domain.tolist(),
                "root_cuts": config.root_cuts.tolist(),
                "occupancy": config.occupancy,
            }
            handle.attrs["contract_json"] = json.dumps(geometry, allow_nan=False)
            group = handle.create_group("state")
            group.attrs["iteration"] = state.iteration
            group.create_dataset("orbitals", data=state.orbitals, compression="gzip", compression_opts=1)
            _write_patches(group.create_group("ks_patches"), state.ks_patches)
            group.create_dataset(
                "hartree_coefficients", data=state.hartree_coefficients, compression="gzip", compression_opts=1
            )
            _write_patches(group.create_group("hartree_patches"), state.hartree_patches)
            values = {key: iteration_result.history[-1][key] for key in ("total_energy", "ks_estimator")}
            handle.create_dataset("history_json", data=json.dumps([values], allow_nan=False).encode())
        temporary.replace(target)

def write_iteration_history(output_directory: Path, iteration_result: IterationResult) -> None:
    """Save the adaptive history."""
    _write_history(output_directory / "adaptive_history.csv", iteration_result.history)
def iteration_summary(iteration_result: IterationResult) -> dict[str, Any]:
    """Return the current energy and mesh sizes."""

    final = iteration_result.history[-1]
    summary = {
        "terminal": bool(iteration_result.terminal),
        "stop_reason": iteration_result.stop_reason,
        "final_iteration": int(final["iteration"]),
        "final_ks_dofs": int(final["ks_total_dofs"]),
        "final_hartree_dofs": int(final["hartree_total_dofs"]),
        "final_total_energy": float(final["total_energy"]),
    }
    return summary

def _write_history(path: Path, history: tuple[dict[str, Any], ...]) -> None:
    temporary_file = path.with_suffix(".tmp.csv")
    field_names = list(dict.fromkeys(key for row in history for key in row))
    with temporary_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(history)
        stream.flush()
        os.fsync(stream.fileno())
    _commit_file(temporary_file, path)

def _atomic_json(path: Path, value: Any) -> None:
    temporary_file = path.with_suffix(".tmp.json")
    with temporary_file.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _commit_file(temporary_file, path)
