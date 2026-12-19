"""
Tally dascore's processing beyond the gate on dasrust patches, and viz.

Every method attached to Patch that is neither patch core nor in the gate
subset (docs/mvp_api.md), and every viz function, runs the examples of
its docstring with dascore and with dasrust, as written and then on a few
generated patches standing in for the example patch. The outcomes, the
values each statement binds or shows among them, are compared as the
boundary tests compare them. A method whose examples never call it (none,
or numpy's own) runs the call listed in CALLS.

    OMP_NUM_THREADS=1 .venv/bin/python bench/processing.py LABEL

writes bench/results/tally/LABEL.json: per method and patch, "pass", "fail"
(with the first difference), "dascore raises" (the example fails on
dascore's own patch, so nothing is measured), "unstable" (two runs on
dascore differ, as an unseeded generator makes them) or "uncompared" (it
binds a value the comparator has no rule for).
"""

import argparse
import doctest
import inspect
import json
import re
import sys
import warnings
from pathlib import Path

import dascore
import matplotlib
import numpy as np

import dasrust

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))

from dascore.utils.identity import _WARNED_RANDOM_IDS

from boundary import Outcome, assert_same
from proc.signal_cases import build_signal, signal_case

RESULTS = Path(__file__).parent / "results" / "tally"
MVP = (Path(__file__).parents[1] / "docs" / "mvp_api.md").read_text()
EXAMPLE = "dc.get_example_patch()"
# dascore modules examples import from, and dasrust's in their place.
MODULES = {
    "dascore.examples": "dasrust.examples",
    "dascore.core.coords": "dasrust.core",
}
# Generated stand-ins for the example patch: two dimensions, distance and time.
SEEDS = (2, 4, 7)
# Calls for the methods whose docstrings hold no example.
CALLS = {
    "all": "out = patch.all('time')",
    "any": "out = patch.any('time')",
    "first": "out = patch.first('time')",
    "last": "out = patch.last('distance')",
    "median": "out = patch.median('time')",
    "check_attrs": "out = patch.check_attrs({'data_units': None})",
    "check_coords": "out = patch.check_coords(dims=('distance', 'time'))",
    "dispersion_phase_shift": (
        "out = patch.dispersion_phase_shift("
        "np.arange(1000.0, 3000.0, 100.0), approx_resolution=2.0)"
    ),
    "flat_dump": "out = patch.flat_dump()",
    "get_registered_namespaces": "out = sorted(patch.get_registered_namespaces())",
    "summary": "out = patch.summary",
    # docstrings of numpy's ufuncs, whose examples call numpy only
    **{
        name: f"out = patch.{name}()"
        for name in ("exp", "log", "log10", "log2", "is_finite", "isinf", "isnan")
    },
    **{
        name: f"out = (patch.{name}(2), patch.{name}(patch))"
        for name in ("add", "subtract", "multiply", "divide", "maximum", "minimum")
    },
    **{
        name: f"out = patch.dft('time', real=True).{name}()"
        for name in (
            "spectral_entropy",
            "spectral_flatness",
            "spectral_kurtosis",
            "spectral_peak_amplitude",
            "spectral_peak_frequency",
        )
    },
}
# Objects with no equality of their own, compared by what they print.
OPAQUE = {"PatchWindow", "PatchImpulseWindow", "Recipe"}
PRELUDE = [
    "import numpy as np",
    "import dascore as dc",
    "patch = dc.get_example_patch()",
]


def _names(prefix: str) -> set[str]:
    line = next(x for x in MVP.splitlines() if x.startswith(prefix))
    return set(re.findall(r"`(\w+)`", line))


def methods() -> list[str]:
    """The processing methods attached to Patch beyond patch core and the gate."""
    start = MVP.index("**Processing from dascore: the gate subset.**")
    gate = MVP[start : MVP.index("The other processing methods", start)]
    skip = _names("- Methods: `new`") | _names("- Properties: `data`")
    skip |= set(re.findall(r"`(\w+)`", gate.split("\n", 1)[1]))
    out = []
    for name in dir(dascore.Patch):
        static = inspect.getattr_static(dascore.Patch, name)
        if name.startswith("_") or name in skip or isinstance(static, property):
            continue
        out.append(name)
    return out


def viz() -> list[str]:
    """The viz functions a patch carries."""
    space = dascore.get_example_patch().viz
    return [
        n for n in dir(space) if not n.startswith("_") and callable(getattr(space, n))
    ]


def invokes(statements: list[str], name: str) -> bool:
    """Whether statements call the target on something other than numpy."""
    code = re.sub(rf"\bnp\.{name}\b", "", "".join(statements))
    return f".{name}" in code


def source(name: str, doc: str | None) -> list[str]:
    """
    The statements of a docstring's examples, if they call the target;
    else the prelude and the listed call.
    """
    examples = doctest.DocTestParser().get_examples(doc or "")
    statements = [x.source for x in examples]
    return statements if invokes(statements, name) else [*PRELUDE, CALLS[name]]


def _run(statement: str, namespace: dict, index: int) -> None:
    """Run one statement; an expression's value is kept as `said_<index>`."""
    try:
        code = compile(statement, "<example>", "eval")
    except SyntaxError:
        exec(compile(statement, "<example>", "exec"), namespace)
        return
    namespace[f"said_{index}"] = eval(code, namespace)


def _axes(value):
    """What a plot shows: limits, labels, images and lines."""
    images = [(np.asarray(x.get_array()), tuple(x.get_extent())) for x in value.images]
    lines = [
        (np.asarray(x.get_xdata()), np.asarray(x.get_ydata())) for x in value.lines
    ]
    return {
        "xlim": tuple(value.get_xlim()),
        "ylim": tuple(value.get_ylim()),
        "labels": (value.get_xlabel(), value.get_ylabel(), value.get_title()),
        "images": images,
        "lines": lines,
    }


def _shown(value):
    """A value as compared: plots as what they show, opaque objects by repr."""
    if hasattr(value, "get_axes"):
        return [_axes(x) for x in value.get_axes()]
    if hasattr(value, "get_xlim"):
        return _axes(value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [_shown(x) for x in value.ravel()]
    return repr(value) if type(value).__name__ in OPAQUE else value


def _kept(namespace) -> dict:
    """The values an example bound, as compared."""
    out = {}
    for key, value in namespace.items():
        if key.startswith("_") or inspect.ismodule(value) or inspect.isclass(value):
            continue
        if isinstance(value, np.random.Generator):
            continue
        if callable(value) and not hasattr(value, "dims"):
            continue
        out[key] = _shown(value)
    return out


def _spelled(lib, statement: str, given) -> str:
    """A statement as it runs with lib: dasrust imported where dascore was."""
    if lib is dasrust:
        statement = re.sub(
            r"^import dascore$", "import dasrust as dascore", statement, flags=re.M
        )
        statement = statement.replace("import dascore as dc", "import dasrust as dc")
        for theirs, ours in MODULES.items():
            statement = statement.replace(
                f"from {theirs} import", f"from {ours} import"
            )
    return statement if given is None else statement.replace(EXAMPLE, "_given")


def execute(lib, statements: list[str], given=None) -> Outcome:
    """Run an example with lib as dc, the given patch standing in for the example."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    np.random.seed(0)  # noqa: NPY002 (examples draw from the global generator)
    _WARNED_RANDOM_IDS.clear()  # dascore warns of a random id once a session
    namespace = {"_given": given}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            for index, statement in enumerate(statements):
                _run(_spelled(lib, statement, given), namespace, index)
            error = None
        except Exception as exc:
            error = exc
    out = Outcome(
        _kept(namespace), error, tuple((w.category, str(w.message)) for w in caught)
    )
    plt.close("all")
    return out


def _given(seed, lib=dascore):
    """A generated patch to stand in for the example patch, or None."""
    return None if seed is None else build_signal(lib, signal_case(seed))


def measure(code: list[str], seed=None) -> str:
    """One example on one patch: pass, fail and the difference, or dascore raises."""
    given = [_given(seed, lib) for lib in (dascore, dasrust)]
    if seed is not None and EXAMPLE not in "".join(code):
        return "no example patch"
    expected = execute(dascore, code, given[0])
    if expected.error is not None:
        return f"dascore raises: {type(expected.error).__name__}"

    def again():
        return execute(dascore, code, _given(seed))

    try:
        assert_same(expected, again(), again, provenance=False)
    except (AssertionError, TypeError) as exc:
        return f"unstable: {str(exc)[:200]}"
    actual = execute(dasrust, code, given[1])
    try:
        assert_same(expected, actual, again)
    except AssertionError as exc:
        return f"fail: {str(exc)[:300]}"
    except TypeError as exc:
        return f"uncompared: {exc}"
    return "pass"


def main():
    """Measure every method and viz function, and write the tally."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("label", help="the tally's name: results/tally/LABEL.json")
    args = parser.parse_args()
    targets = [(n, getattr(dascore.Patch, n).__doc__) for n in methods()]
    space = type(dascore.get_example_patch().viz)
    targets += [(f"viz.{n}", getattr(space, n).__doc__) for n in viz()]
    table = {}
    for name, doc in targets:
        code = source(name.removeprefix("viz."), doc)
        table[name] = {"example": measure(code)}
        table[name].update({f"generated {s}": measure(code, s) for s in SEEDS})
        print(name, table[name])
    counts = {}
    for row in table.values():
        for outcome in row.values():
            kind = outcome.split(":")[0]
            counts[kind] = counts.get(kind, 0) + 1
    out = {"threads": dasrust.get_num_threads(), "counts": counts, "methods": table}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{args.label}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
