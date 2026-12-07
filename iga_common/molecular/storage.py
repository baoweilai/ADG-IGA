"""Store molecular mesh fields and serialize access to result directories."""

import os
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import h5py
import numpy as np

from iga_common.discretization.model import Patch

@dataclass(frozen=True)
class AdaptiveState:
    """Store the fields for one complete adaptive iteration."""

    iteration: int
    ks_patches: tuple[Patch, ...]
    next_ks_patches: tuple[Patch, ...]
    hartree_patches: tuple[Patch, ...]
    next_hartree_patches: tuple[Patch, ...]
    orbitals: np.ndarray
    hartree_coefficients: np.ndarray

@dataclass(frozen=True)
class IterationResult:
    """Store the adaptive state and history."""

    state: AdaptiveState
    history: tuple[dict[str, Any], ...]
    terminal: bool
    stop_reason: str

class OutputDirectoryLock:
    """Hold the single-writer lock for one output directory."""

    def __init__(self, output_directory: Path) -> None:
        self.output_directory = output_directory.resolve()
        self._stream: Any = None

    def __enter__(self) -> "OutputDirectoryLock":
        self.output_directory.mkdir(parents=True, exist_ok=True)
        lock_path = self.output_directory / ".run.lock"
        stream = lock_path.open("a+b")
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                raise
        elif os.name == "nt":
            import msvcrt

            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                stream.close()
                raise
        else:
            stream.close()
        self._stream = stream
        return self

    def __exit__(
        self,
        _exception_type: type[BaseException] | None,
        _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        if os.name == "posix":
            import fcntl

            fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        else:
            import msvcrt

            self._stream.seek(0)
            msvcrt.locking(self._stream.fileno(), msvcrt.LK_UNLCK, 1)
        self._stream.close()
        self._stream = None

def _write_patches(group: h5py.Group, patches: tuple[Patch, ...]) -> None:
    group.attrs["count"] = len(patches)
    for index, patch in enumerate(patches):
        patch_group = group.create_group(f"patch_{index:06d}")
        patch_group.attrs["uid"] = patch.uid
        patch_group.attrs["parent_uid"] = patch.parent_uid
        patch_group.attrs["level"] = patch.level
        patch_group.attrs["degree"] = patch.degree
        patch_group.create_dataset("coarse_index", data=patch.coarse_index)
        patch_group.create_dataset("box", data=patch.box)
        patch_group.create_dataset("element_counts", data=patch.element_counts)
        patch_group.create_dataset("cell_sizes", data=patch.cell_sizes)
        patch_group.create_dataset("dof_shape", data=patch.dof_shape)
        patch_group.create_dataset("active_cells", data=patch.active_cells)
        patch_group.create_dataset("basis_active", data=patch.basis_active)
        patch_group.create_dataset("full_dofs", data=patch.full_dofs)
        patch_group.create_dataset("dofs", data=patch.dofs)
        for axis, values in enumerate(patch.knots):
            patch_group.create_dataset(f"knots_{axis}", data=values)
        for axis, values in enumerate(patch.nodes):
            patch_group.create_dataset(f"nodes_{axis}", data=values)

def _read_patches(group: h5py.Group) -> tuple[Patch, ...]:
    patches: list[Patch] = []
    patch_count = _read_integer_attribute(group.attrs, "count")
    for index in range(patch_count):
        patch_group = group[f"patch_{index:06d}"]
        patches.append(
            Patch(
                uid=_read_integer_attribute(patch_group.attrs, "uid"),
                parent_uid=_read_integer_attribute(patch_group.attrs, "parent_uid"),
                level=_read_integer_attribute(patch_group.attrs, "level"),
                coarse_index=np.asarray(patch_group["coarse_index"], dtype=np.int64),
                box=np.asarray(patch_group["box"], dtype=np.float64),
                element_counts=np.asarray(patch_group["element_counts"], dtype=np.int64),
                degree=_read_integer_attribute(patch_group.attrs, "degree"),
                knots=tuple(np.asarray(patch_group[f"knots_{axis}"], dtype=np.float64) for axis in range(3)),
                cell_sizes=np.asarray(patch_group["cell_sizes"], dtype=np.float64),
                nodes=tuple(np.asarray(patch_group[f"nodes_{axis}"], dtype=np.float64) for axis in range(3)),
                dof_shape=np.asarray(patch_group["dof_shape"], dtype=np.int64),
                active_cells=np.asarray(patch_group["active_cells"], dtype=np.bool_),
                basis_active=np.asarray(patch_group["basis_active"], dtype=np.bool_),
                full_dofs=np.asarray(patch_group["full_dofs"], dtype=np.int64),
                dofs=np.asarray(patch_group["dofs"], dtype=np.int64),
            )
        )
    return tuple(patches)

def _read_integer_attribute(attributes: h5py.AttributeManager, name: str) -> int:
    value = attributes[name]
    return int(value)

def _commit_file(temporary_file: Path, target_file: Path) -> None:
    os.replace(temporary_file, target_file)
    _fsync_directory(target_file.parent)

def _fsync_directory(path: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
