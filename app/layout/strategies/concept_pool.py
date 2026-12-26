"""The concept searches of a request, side by side.

The planner is pure Python, so threads would only take turns: each search gets a process of its
own.  The processes are started once and kept.  Where they cannot be had (switched off, too few
cores, inside a daemon process, no shared memory, a worker killed for lack of memory) the same
searches run one after the other in this process, with the same results.
"""
from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from typing import Dict, List, Optional, Sequence

from ...config import CONCEPT_WORKERS, LOG_LEVEL
from .concepts import generate_concept

logger = logging.getLogger(__name__)

# what creating or feeding a pool raises where processes cannot be had (BrokenProcessPool is a RuntimeError)
_NO_POOL = (OSError, RuntimeError, ImportError)

_lock = threading.Lock()
_pool: Optional[ProcessPoolExecutor] = None


def _search(concept: str, budget_s: float, arguments: dict) -> List[Dict]:
    """One search.  The deadline counts from when it starts, not from when it was asked for."""
    return generate_concept(concept, **arguments, deadline=time.perf_counter() + budget_s)


def _exit_with_server() -> None:
    """A worker waiting for work never notices that the server was killed; this does."""
    server = multiprocessing.parent_process()
    if server is not None:
        server.join()
        os._exit(0)


def _start_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C is the server's to handle; it stops the workers
    threading.Thread(target=_exit_with_server, daemon=True).start()
    logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO),
                        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")


def _ready() -> None:
    """Nothing to do: taking this task makes a worker load the planner."""


def _shared_pool() -> Optional[ProcessPoolExecutor]:
    global _pool
    if CONCEPT_WORKERS < 2 or multiprocessing.current_process().daemon:
        return None
    with _lock:
        if _pool is None:
            # "spawn" everywhere: forking a server that already runs threads can deadlock
            _pool = ProcessPoolExecutor(CONCEPT_WORKERS, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=_start_worker)
        return _pool


def _no_workers(exc: Exception) -> None:
    logger.warning("Concept searches run one at a time: no worker processes (%s)", type(exc).__name__)
    shutdown()


def warm_up() -> None:
    """Start the workers before the first request needs them (they take a while to load).  Does not wait."""
    try:
        pool = _shared_pool()
        if pool is not None:
            for _ in range(CONCEPT_WORKERS):
                pool.submit(_ready)
    except _NO_POOL as exc:
        _no_workers(exc)


def shutdown() -> None:
    """Stop the worker processes; the next search starts new ones."""
    global _pool
    with _lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


class ConceptSearches:
    """The searches of one request: started together, read one by one.

    ``arguments`` are those of ``generate_concept`` (all but the concept and the deadline) and
    ``budget_s`` is the time one search may take.  No search is begun one at a time after
    ``start_by`` (a ``time.perf_counter`` value), and none is waited for after
    ``start_by + budget_s``.
    """

    def __init__(self, concepts: Sequence[str], arguments: dict, budget_s: float, start_by: float):
        self.arguments, self.budget_s, self.start_by = arguments, budget_s, start_by
        self._futures: Dict[str, Future] = {}
        if len(concepts) < 2:
            return
        try:
            pool = _shared_pool()
            if pool is not None:
                self._futures = {concept: pool.submit(_search, concept, budget_s, arguments) for concept in concepts}
        except _NO_POOL as exc:
            _no_workers(exc)

    def plans(self, concept: str) -> List[Dict]:
        """The plans of ``concept``; none when it has none, fails or is out of time.  Never raises:
        an extra idea must not cost the answer."""
        try:
            future = self._futures.get(concept)
            if future is not None:
                try:
                    return future.result(timeout=max(0.0, self.start_by + self.budget_s - time.perf_counter()))
                except BrokenProcessPool:
                    logger.warning("A concept worker stopped; searching here instead")
                    self._futures = {}
                    shutdown()
            if time.perf_counter() >= self.start_by:
                return []
            return _search(concept, self.budget_s, self.arguments)
        except FutureTimeout:
            logger.warning("Concept %s: out of time", concept)
        except Exception as exc:
            logger.warning("Concept %s failed: %s", concept, exc)
        return []

    def close(self) -> None:
        """Drop the searches that have not started."""
        for future in self._futures.values():
            future.cancel()
