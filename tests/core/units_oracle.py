"""
dascore's answers to unit questions, each as a session's first call gives it.

tests/core/test_units.py runs this as its own process, one to a pint disk
cache (empty, or warmed), so the registry is the one a fresh session builds
from that cache. It prints "ready" once the registry is built; then each
line it reads is a JSON list of questions, `[op, *args]`, and each line it
writes a JSON list of `[answer, noisy]`: the answer's repr (the error's,
where dascore raises) and whether the call warned, logged through pint or
raised. Before each question the registry is put back as it was built and
every cache dascore and pint keep of unit answers is emptied, so no answer
follows from an earlier one.
"""

import json
import logging
import sys
import warnings

import dascore.units as du

UREG = du.get_registry()

ORACLE = {
    "spelled": lambda s: du.get_quantity_str(du.get_quantity(s)),
    "matched": du.units_match,
    "factors": du.conversion_factors,
    "simplest": lambda s: du.get_factor_and_unit(s, simplify=True)[1],
}


def caches() -> list:
    """The functions pint and dascore memoize, whose caches a call fills."""
    found = []
    for name, module in list(sys.modules.items()):
        if not (name == "dascore.units" or name.split(".")[0] == "pint"):
            continue
        for value in list(vars(module).values()):
            inside = vars(value).values() if isinstance(value, type) else []
            for item in [value, *inside]:
                item = getattr(item, "__func__", item)
                if callable(getattr(item, "cache_clear", None)):
                    found.append(item)
    return found


# what a call can change: the units pint makes as it parses, and its caches
DICTS = [UREG._units, UREG._base_units_cache, *vars(UREG._cache).values()]
BUILT = [dict(d) for d in DICTS]
MEMOS = caches()


def first_call(op: str, args: list) -> list:
    """The answer to one question from the registry as built, and whether
    the call was noisy.
    """
    for held, built in zip(DICTS, BUILT, strict=True):
        held.clear()
        held.update(built)
    for memo in MEMOS:
        memo.cache_clear()
    logged = []
    handler = logging.Handler()
    handler.emit = logged.append
    logger = logging.getLogger("pint")
    logger.addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            answer = repr(ORACLE[op](*args))
    except Exception as error:  # what the core must not answer
        return [repr(error), True]
    finally:
        logger.removeHandler(handler)
    return [answer, bool(caught or logged)]


def main():
    """Answer each line of questions."""
    out = sys.stdout
    out.write("ready\n")
    out.flush()
    for line in sys.stdin:
        answers = [first_call(op, args) for op, *args in json.loads(line)]
        out.write(json.dumps(answers) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
