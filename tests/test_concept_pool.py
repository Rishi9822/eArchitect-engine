"""The design concepts searched side by side: same plans as one at a time, and never a failed request."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from shapely.geometry import Polygon

from app.layout.strategies import concept_pool
from app.layout.strategies.concepts import generate_concept
from tests.test_design_options import _pentagon_specs

PENTAGON = Polygon([(1, 1), (17, 1), (21, 8), (10, 15), (-1, 8)])
BUDGET_S = 120.0                                    # generous: no search here may stop for lack of time


def _arguments() -> dict:
    return {"inner_polygon": PENTAGON, "specs": _pentagon_specs(), "facing": "south"}


def _searches(concepts, start_by=None):
    return concept_pool.ConceptSearches(
        concepts, _arguments(), BUDGET_S, time.perf_counter() + BUDGET_S if start_by is None else start_by)


def _rooms(plans):
    return [(plan["variation"], sorted((name, leaf.polygon.wkt) for name, leaf in plan["room_leaves"].items()),
             plan["footprint_polygon"].wkt) for plan in plans]


@pytest.fixture
def workers(monkeypatch):
    """Two worker processes, also on a computer that would not use any."""
    monkeypatch.setattr(concept_pool, "CONCEPT_WORKERS", 2)
    concept_pool.shutdown()
    yield
    concept_pool.shutdown()


def test_searches_side_by_side_find_the_same_plans(workers):
    searches = _searches(["court", "side"])
    assert set(searches._futures) == {"court", "side"}
    for concept in ("court", "side"):
        alone = generate_concept(concept, **_arguments())
        assert alone and _rooms(searches.plans(concept)) == _rooms(alone)


def _running(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, pid)             # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102        # WAIT_TIMEOUT: still alive
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)                 # not on Windows: there signal 0 is Ctrl+C
    except ProcessLookupError:
        return False
    return True


def test_workers_do_not_outlive_a_killed_server():
    server = (
        "import time\n"
        "from app.layout.strategies import concept_pool\n"
        "concept_pool.CONCEPT_WORKERS = 2\n"
        "concept_pool.warm_up()\n"
        "pool = concept_pool._shared_pool()\n"
        "pool.submit(concept_pool._ready).result()\n"
        "print(*pool._processes, flush=True)\n"
        "time.sleep(300)\n"
    )
    root = str(Path(__file__).resolve().parents[1])
    process = subprocess.Popen([sys.executable, "-c", server], cwd=root, env={**os.environ, "PYTHONPATH": root},
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        pids = [int(pid) for pid in process.stdout.readline().split()]
        assert pids and all(_running(pid) for pid in pids)
    finally:
        process.kill()                  # no chance to tidy up
        process.wait()
        process.stdout.close()
    until = time.monotonic() + 60
    while any(_running(pid) for pid in pids) and time.monotonic() < until:
        time.sleep(0.2)
    assert not any(_running(pid) for pid in pids)


def test_without_worker_processes_the_searches_still_run(workers, monkeypatch):
    def no_shared_memory():
        raise OSError("no semaphores")

    monkeypatch.setattr(concept_pool, "_shared_pool", no_shared_memory)
    concept_pool.warm_up()
    searches = _searches(["court", "side"])
    assert not searches._futures and searches.plans("side")


def test_workers_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(concept_pool, "CONCEPT_WORKERS", 0)
    concept_pool.shutdown()
    searches = _searches(["court", "side"])
    assert concept_pool._pool is None and not searches._futures


def test_a_failing_search_costs_only_its_own_idea(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(concept_pool, "CONCEPT_WORKERS", 0)
    monkeypatch.setattr(concept_pool, "generate_concept", broken)
    assert _searches(["court", "side"]).plans("court") == []


def test_no_search_is_started_after_the_cut_off(monkeypatch):
    monkeypatch.setattr(concept_pool, "CONCEPT_WORKERS", 0)
    monkeypatch.setattr(concept_pool, "generate_concept", lambda *args, **kwargs: pytest.fail("searched"))
    assert _searches(["court", "side"], start_by=time.perf_counter() - 1.0).plans("court") == []
