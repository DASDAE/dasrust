"""
What keeps a comparison fair, shared by the drivers: each library in its own
subprocess, their rounds interleaved, rows over about 1 GB taken across at
least three of them on a quiet box, and calls under a millisecond timed in
loops.
"""

import statistics
import time

# A row loading more than this takes at least LARGE_ROUNDS rounds, each on a
# box whose one-minute load is under MAX_LOAD.
LARGE_BYTES = 2**30
LARGE_ROUNDS = 3
MAX_LOAD = 2.0
# A call quicker than this is timed in loops of LOOP calls.
SUB_MS = 1e-3
LOOP = 1_000
# The engine's pool at one thread, for the one-thread column.
ONE_THREAD = {"DASRUST_NUM_THREADS": "1"}


def order(who, round_: int) -> list:
    """The contenders in a round's order: as given, reversed in odd rounds."""
    return list(who) if round_ % 2 == 0 else list(reversed(who))


def rounds_for(nbytes: float, rounds: int) -> int:
    """The rounds a row takes: at least LARGE_ROUNDS past LARGE_BYTES."""
    return max(rounds, LARGE_ROUNDS) if nbytes > LARGE_BYTES else rounds


def env_for(who: str) -> dict:
    """The environment a contender's subprocess adds."""
    return ONE_THREAD if who.endswith(" 1t") else {}


def per_call(call, state, single: float) -> float:
    """
    Seconds per call: single, one call's time, or where that is under a
    millisecond, a loop of LOOP calls.
    """
    if single >= SUB_MS:
        return single
    start = time.perf_counter()
    for _ in range(LOOP):
        call(state)
    return (time.perf_counter() - start) / LOOP


def combined(rounds: list[dict], fields=("first_s", "again_s")) -> dict:
    """
    One contender's rounds as one result: each field the median of the
    rounds that have it, with the per-round values beside it as
    field_rounds, None where a round has none, so rounds stay paired with
    other contenders'; peak RSS the highest, setup RSS the lowest. A failed
    round marks the result failed, its other rounds' times kept.
    """
    good = [x for x in rounds if "error" not in x]
    out = dict(good[0]) if good else {}
    for field in fields:
        values = [x.get(field) for x in rounds]
        if timed := [x for x in values if x is not None]:
            out[field] = statistics.median(timed)
            out[f"{field}_rounds"] = values
    for field, pick in (("peak_rss", max), ("setup_rss", min)):
        if good and all(field in x for x in good):
            out[field] = pick(x[field] for x in good)
    out["load_start"] = [x.get("load_start") for x in rounds]
    out["rounds_run"] = len(good)
    if errors := [x["error"] for x in rounds if "error" in x]:
        out["error"], out["errors"] = errors[0], errors
    return out
