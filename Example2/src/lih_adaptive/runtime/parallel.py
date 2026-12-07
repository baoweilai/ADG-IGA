"""Run deterministic element blocks across the allocated CPU cores."""

from collections.abc import Callable, Iterator
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from typing import TypeVar

from threadpoolctl import threadpool_limits

ResultType = TypeVar("ResultType")

@lru_cache(maxsize=1)
def configured_worker_count() -> int:
    """Set the worker count within the available CPU cores."""

    raw_count = os.environ.get("LIH_PARALLEL_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "12"))
    requested = int(raw_count)
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(requested, available)

@lru_cache(maxsize=1)
def configured_sparse_thread_count() -> int:
    """Return the native BLAS thread count for sparse factorization phases."""

    raw_count = os.environ.get("LIH_SPARSE_THREADS", "1")
    requested = int(raw_count)
    if hasattr(os, "sched_getaffinity"):
        available = len(os.sched_getaffinity(0))
    else:
        available = os.cpu_count()
    return min(requested, available)

def sparse_blas_threads() -> threadpool_limits:
    """Limit native BLAS threads during sequential sparse solver phases."""

    return threadpool_limits(limits=configured_sparse_thread_count(), user_api="blas")

@lru_cache(maxsize=None)
def _thread_pool(worker_count: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="LiH")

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
