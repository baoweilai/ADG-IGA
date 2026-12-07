"""Run deterministic element blocks across the allocated CPU cores."""

from collections.abc import Callable, Iterator
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import TypeVar

from threadpoolctl import threadpool_limits

ResultType = TypeVar("ResultType")

@lru_cache(maxsize=1)
def configured_worker_count() -> int:
    """Return the requested worker count, capped by the process CPU affinity."""

    raw_count = os.environ.get("METHANE_PARALLEL_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "12"))
    requested = int(raw_count)
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(requested, available)

@lru_cache(maxsize=1)
def configured_sparse_thread_count() -> int:
    """Return the native BLAS thread count for sparse factorization phases."""

    raw_count = os.environ.get("METHANE_SPARSE_THREADS", "1")
    requested = int(raw_count)
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(requested, available)

@lru_cache(maxsize=1)
def _windows_openblas():
    """Control the installed Windows OpenBLAS library directly."""

    path = Path(sys.prefix) / "Library" / "bin" / "openblas.dll"
    if not path.is_file():
        return None
    library = ctypes.CDLL(str(path))
    library.openblas_get_num_threads.restype = ctypes.c_int
    library.openblas_set_num_threads.argtypes = (ctypes.c_int,)
    return library

@contextmanager
def sparse_blas_threads():
    """Limit native BLAS threads during sequential sparse solver phases."""

    count = configured_sparse_thread_count()
    openblas = _windows_openblas() if sys.platform == "win32" else None
    previous = openblas.openblas_get_num_threads() if openblas is not None else 0
    with threadpool_limits(limits=count, user_api="blas"):
        if openblas is not None:
            openblas.openblas_set_num_threads(count)
        try:
            yield
        finally:
            if openblas is not None:
                openblas.openblas_set_num_threads(previous)

@lru_cache(maxsize=None)
def _thread_pool(worker_count: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="methane")

def map_element_blocks(
    function: Callable[[int, int], ResultType],
    item_count: int,
    minimum_items_per_task: int,
    maximum_items_per_task: int | None = None,
) -> Iterator[ResultType]:
    """Yield ordered block results while executing independent blocks in parallel."""

    if item_count == 0:
        return
    worker_count = configured_worker_count()
    task_count = min(worker_count, max(1, (item_count + minimum_items_per_task - 1) // minimum_items_per_task))
    block_size = (item_count + task_count - 1) // task_count
    if maximum_items_per_task is not None:
        block_size = min(block_size, maximum_items_per_task)
    starts = tuple(range(0, item_count, block_size))
    stops = tuple(min(item_count, start + block_size) for start in starts)
    if worker_count == 1 or task_count == 1:
        for start, stop in zip(starts, stops, strict=True):
            yield function(start, stop)
        return
    pool = _thread_pool(worker_count)
    pending = deque()
    batches = iter(zip(starts, stops, strict=True))
    for _ in range(min(len(starts), 2 * worker_count)):
        start, stop = next(batches)
        pending.append(pool.submit(function, start, stop))
    for start, stop in batches:
        result = pending.popleft().result()
        pending.append(pool.submit(function, start, stop))
        yield result
    while pending:
        yield pending.popleft().result()
