import csv
import os
from pathlib import Path
from typing import Any

from iga_common.molecular.storage import (
    AdaptiveState, IterationResult, OutputDirectoryLock, _commit_file, _read_patches, _write_patches,
)

def write_summary(result: IterationResult) -> dict[str, Any]:
    """Return the current energy and mesh sizes."""

    final = result.history[-1]
    summary = {
        "terminal": bool(result.terminal),
        "stop_reason": result.stop_reason,
        "final_iteration": int(final["iteration"]),
        "final_ks_dofs": int(final["ks_total_dofs"]),
        "final_hartree_dofs": int(final["hartree_total_dofs"]),
        "final_total_energy": float(final["total_energy"]),
    }
    return summary

def save_history(path: Path, history: tuple[dict[str, Any], ...]) -> None:
    temporary_file = path.with_suffix(".tmp.csv")
    field_names = list(history[0].keys())
    with temporary_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(history)
        stream.flush()
        os.fsync(stream.fileno())
    _commit_file(temporary_file, path)
