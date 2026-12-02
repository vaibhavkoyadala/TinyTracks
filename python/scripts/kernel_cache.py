"""Serve with the kernels that BEAM search found, without searching at request time.

tinygrad runs BEAM search only when BEAM >= 1, and then looks up its own disk cache (table
`beam_search_<version>`, keyed by kernel AST, width, device and suffix) before searching. Serving
normally runs with BEAM=0, so the cache is never read.

tuned_kernels(width) turns BEAM on for the duration of a generate call, and replaces the search
with a cache lookup: a cached result is applied, and a miss keeps tinygrad's default kernel. So
serving never runs a search, and an uncached kernel is never slowed down by one.

The patch is active only inside tuned_kernels, so the benchmarks (which search on purpose) are
unaffected. Everything runs on the GpuWorker thread, so thread-local state is enough.
"""
from __future__ import annotations

import contextlib
import threading

from tinygrad.codegen.opt import search as _search
from tinygrad.helpers import CACHELEVEL, Context, diskcache_get

_state = threading.local()
_original_beam_search = _search.beam_search


def _cache_only_beam_search(s, rawbufs, var_vals, amt, allow_test_size=True, disable_cache=0):
    width = getattr(_state, "width", None)
    if width is None:  # not serving: the normal search
        return _original_beam_search(s, rawbufs, var_vals, amt, allow_test_size, disable_cache)
    key = {"ast": s.ast.key, "amt": width, "allow_test_size": allow_test_size,
           "device": s.ren.target.device, "suffix": s.ren.suffix}
    val = diskcache_get("beam_search", key) if CACHELEVEL >= 1 else None
    if val is None:
        return s  # no tuned kernel for this op: keep the default
    ret = s.copy()
    for opt in val[len(s.applied_opts):]:
        ret.apply_opt(opt)
    return ret


_search.beam_search = _cache_only_beam_search


@contextlib.contextmanager
def tuned_kernels(width: int | None):
    """Compile and run inside this block with the cached kernels for `width`. None or 0 means defaults."""
    if not width:
        yield
        return
    _state.width = width
    try:
        with Context(BEAM=1):
            yield
    finally:
        _state.width = None


def best_width(store, model_id: str) -> int | None:
    """The width with the lowest decode ms/token across this model's benchmark jobs, as the Kernels
    panel reports it. None when no benchmark ran, or when the baseline (0, no kernel search) won."""
    best = None
    for job in store.list_jobs():
        if job["model_id"] != model_id:
            continue
        for row in store.list_results(job["id"]):
            ms = row.get("decode_ms_per_token")
            if ms is None:
                continue
            if best is None or ms < best[0]:
                best = (ms, row["beam"])
    if best is None or best[1] <= 0:
        return None
    return best[1]
