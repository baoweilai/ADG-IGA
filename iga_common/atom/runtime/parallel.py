"""Run deterministic element blocks across the allocated CPU cores."""

from collections.abc import Callable, Iterator

from collections import deque

from concurrent.futures import ThreadPoolExecutor

import ctypes

from functools import lru_cache

import os

from pathlib import Path

import sys

from threading import local

from typing import TypeVar

from threadpoolctl import threadpool_limits

ResultType = TypeVar("ResultType")

_ELEMENT_WORKER_STATE = local()

@lru_cache(maxsize=1)
def configured_worker_count() -> int:
    """Return the requested worker count, capped by the process CPU affinity."""

    raw_count = os.environ.get("METHANE_PARALLEL_WORKERS", "12")
    requested = int(raw_count)
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(requested, available)

@lru_cache(maxsize=1)
def configured_sparse_thread_count() -> int:
    """Return the native BLAS thread count for sparse factorization phases."""

    raw_count = os.environ.get("METHANE_SPARSE_THREADS", "4")
    requested = int(raw_count)
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(requested, available)

class _SparseBlasThreads:
    """Limit the loaded OpenBLAS runtime and other detected BLAS backends."""

    def __init__(self, count: int):
        self.count = count
        self.openblas = None
        path = Path(sys.prefix) / "Library" / "bin" / "openblas.dll"
        if sys.platform == "win32" and path.is_file():
            self.openblas = ctypes.CDLL(str(path))
            self.openblas.openblas_get_num_threads.restype = ctypes.c_int
            self.openblas.openblas_set_num_threads.argtypes = (ctypes.c_int,)
        self.previous = 1
        self.limit = threadpool_limits(limits=count, user_api="blas")

    def __enter__(self):
        self.limit.__enter__()
        if self.openblas is not None:
            self.previous = self.openblas.openblas_get_num_threads()
            self.openblas.openblas_set_num_threads(self.count)
        return self

    def __exit__(self, error_type, error, traceback):
        if self.openblas is not None:
            self.openblas.openblas_set_num_threads(self.previous)
        return self.limit.__exit__(error_type, error, traceback)

def sparse_blas_threads() -> _SparseBlasThreads:
    """Limit native BLAS threads during sequential sparse solver phases."""

    return _SparseBlasThreads(configured_sparse_thread_count())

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
    if worker_count == 1 or getattr(_ELEMENT_WORKER_STATE, "depth", 0) > 0:
        for start, stop in zip(starts, stops, strict=True):
            yield function(start, stop)
        return

    def run_block(start: int, stop: int) -> ResultType:
        previous_depth = getattr(_ELEMENT_WORKER_STATE, "depth", 0)
        _ELEMENT_WORKER_STATE.depth = previous_depth + 1
        try:
            return function(start, stop)
        finally:
            _ELEMENT_WORKER_STATE.depth = previous_depth

    pool = _thread_pool(worker_count)
    ranges = iter(zip(starts, stops, strict=True))
    pending = deque()
    for _ in range(worker_count):
        bounds = next(ranges, None)
        if bounds is None:
            break
        pending.append(pool.submit(run_block, *bounds))
    while pending:
        result = pending.popleft().result()
        bounds = next(ranges, None)
        if bounds is not None:
            pending.append(pool.submit(run_block, *bounds))
        yield result
