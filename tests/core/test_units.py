"""
The units core of the Rust API answers unit strings as dascore does through
pint.

The core answers a unit string where it reads it as pint does and declines
it otherwise. Each answer it gives (the engine's `units_core` hook) must be
dascore's on a session's first call, from a call that neither warns nor
logs, whether pint built the registry from an empty disk cache or a warm
one: factors compare bit for bit, ints apart from floats. The Python
package's calls, which pint answers, agree with dascore's through `both`.
"""

import json
import os
import pickle
import random
import re
import subprocess
import sys
import warnings
from pathlib import Path

import dascore
import dascore.units as du
import numpy as np
import pint
import pytest
from dascore.utils.downloader import fetch, fetcher
from pydantic_core import ValidationError

import dasrust
from boundary import both
from dasrust import _engine

UREG = du.get_registry()
# the releases the core's table is of, as its first line says; as to the
# table, a commit of dascore installed under the pin's version
# (1.0.0b1+g05b03db) is the release
TABLE = Path(__file__).parents[2] / "crates/dasrust-core/src/units/table.rs"
RELEASES = re.match(
    r"//! pint (\S+)'s unit registry as dascore (\S+)'s",
    TABLE.read_text(encoding="utf-8"),
).groups()
ON = (pint.__version__, dascore.__version__.partition("+")[0]) == RELEASES

# Strings files and users give, which the core must answer.
COMMON = [
    *("m", "s", "Hz", "kHz", "ms", "us", "μs", "ns", "km", "cm", "mm", "um"),
    *("μm", "nm", "ft", "m/s", "1/s", "1/m", "m/s/s", "m/s^2", "m/s**2", "m²"),
    *("m^2", "m ** 2", "s⁻¹", "m·s⁻¹", " m ", "meter", "meters", "second"),
    *("seconds", "hertz", "rad", "radian", "radians", "rad/s", "rad/(s·m)"),
    *("strain", "ϵ", "nanostrain", "microstrain", "strain/s", "1/s/m", "K"),
    *("kelvin", "count", "counts", "%", "percent", "permille", "‰", "MB"),
    *("MiB", "kB", "GB/s", "bit", "byte", "degree", "deg", "m/m", "Pa", "N"),
    *("V", "mV", "A", "W", "dimensionless", "PI", "RADIANS", "Radians"),
    *("Radian", "m/(s*m)", "meter / second", "m per s", "m\N{MULTIPLICATION SIGN}s"),
]
POOL = [
    *("m", "s", "Hz", "km", "ft", "inch", "g", "kg", "rad", "strain", "ϵ"),
    *("N", "Pa", "um", "nm", "min", "hour", "day", "mile", "yd", "L", "mL"),
    *("J", "W", "V", "A", "ohm", "count", "%", "MB", "MiB", "bit", "byte"),
    *("degree", "radian", "meter", "second", "microstrain", "PI", "RADIANS"),
    *("dimensionless", "cm", "mm", "us", "ms", "ns", "kHz", "MHz", "lb"),
    *("psi", "atm", "bar", "mbar", "gal", "acre", "knot", "mph", "Gy", "rpm"),
]
JOINS = [" * ", "*", " / ", "/", " ", "·", "⋅", "\N{MULTIPLICATION SIGN}", " per "]
POWERS = ["**2", "^2", "**-1", "^-1", "²", "³", "⁻¹", "**0.5", "**(1/3)", "**3"]
MALFORMED = [
    *("m/", "*m", "m**", "foo", "m//s", "m +", "(m", "m)", "meter$", "m s )"),
    *("1 2", "m,s", "m**x", "/", "**", "m ** ** 2", "kilo", "s^", "m^^2"),
]


@pytest.fixture(autouse=True)
def _core_on():
    """Skip off the releases the core follows."""
    if not ON:
        pytest.skip("pint or dascore is not the release of the core's table")


class Oracles:
    """dascore's first-call answers, from two processes of their own: one
    whose pint disk cache was empty as it built the registry, one whose
    cache was warm (`units_oracle.py`).
    """

    def __init__(self, folder: Path):
        script = Path(__file__).with_name("units_oracle.py")
        # the first builds the cache the second then reads
        self.procs = [self.start(script, folder), self.start(script, folder)]

    @staticmethod
    def start(script: Path, folder: Path) -> subprocess.Popen:
        """An oracle reading pint's cache from `folder`, its registry built."""
        env = {**os.environ, "XDG_CACHE_HOME": str(folder)}
        proc = subprocess.Popen(
            [sys.executable, "-I", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
        )
        assert proc.stdout.readline().strip() == "ready"
        return proc

    def ask(self, questions: list) -> list[list]:
        """Each process's `[answer, noisy]` for each `[op, *args]`."""
        line = json.dumps(questions) + "\n"
        for proc in self.procs:
            proc.stdin.write(line)
            proc.stdin.flush()
        return [json.loads(proc.stdout.readline()) for proc in self.procs]

    def close(self):
        """Let each oracle finish."""
        for proc in self.procs:
            proc.stdin.close()
            proc.wait()


ORACLES: list[Oracles] = []


@pytest.fixture(autouse=True, scope="module")
def _oracles(tmp_path_factory):
    """Start the oracles once a module, from an empty pint cache."""
    if not ON:
        yield
        return
    ORACLES.append(Oracles(tmp_path_factory.mktemp("pint-cache")))
    yield
    ORACLES.pop().close()


def check(op: str, cases) -> tuple[int, list]:
    """How many cases the core answered, and those it answered otherwise
    than dascore's quiet first call from either pint cache.
    """
    answered = []
    for args in cases:
        found, answer = _engine.units_core(op, *args)
        if found:
            answered.append((args, answer))
    wrong = []
    asked = ORACLES[0].ask([[op, *args] for args, _ in answered])
    for (args, answer), *wants in zip(answered, *asked, strict=True):
        # repr tells an int from a float, and each float's bits
        for cache, (want, noisy) in zip(("cold", "warm"), wants, strict=True):
            if noisy or want != repr(answer):
                wrong.append((op, args, answer, want, noisy, cache))
    return len(answered), wrong


def expression(rng: random.Random, depth: int = 0) -> str:
    """A random product, quotient and power of units."""
    terms = []
    for _ in range(rng.randint(1, 3)):
        term = rng.choice(POOL)
        if rng.random() < 0.3:
            term += rng.choice(POWERS)
        if depth == 0 and rng.random() < 0.15:
            term = f"({expression(rng, 1)})"
        terms.append(term)
    text = terms[0]
    for term in terms[1:]:
        text += rng.choice(JOINS) + term
    return text


TEXTS = [expression(random.Random(20261219 + i)) for i in range(1500)]


def dims(text: str):
    """A unit string's dimensions, or None where dascore cannot read it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quantity = du.get_quantity(text)
    except Exception:
        return None
    return None if quantity is None else quantity.dimensionality


class TestNames:
    """Each name pint keys a unit by."""

    def test_every_name_prefix_and_plural(self):
        """Bare, plural and under each prefix: the core's answers are dascore's."""
        # the registry's own names, not the prefixed units parses made
        made = {id(p.converter) for p in UREG._prefixes.values()}
        names = sorted(
            k for k, d in UREG._units.items() if k and id(d.converter) not in made
        )
        prefixes = [p for p in UREG._prefixes if p]
        cases = [*names, *(f"{n}s" for n in names)]
        cases += [p + n for n in names for p in prefixes]
        answered, wrong = check("spelled", [(c,) for c in cases])
        assert not wrong, wrong[:5]
        # most readings are one, unambiguous unit
        assert answered > 0.9 * len(cases)

    def test_common_strings_are_answered(self):
        """What files and users give the core answers, as dascore does."""
        answered, wrong = check("spelled", [(c,) for c in COMMON])
        assert not wrong, wrong[:5]
        assert answered == len(COMMON)

    @pytest.mark.parametrize(
        "text", ["degC", "°C", "degree_Celsius", "degF", "delta_degC", "degC/s"]
    )
    def test_temperatures_are_dascores(self, text):
        """Offset temperatures are left to dascore, and read as it reads them."""
        assert _engine.units_core("spelled", text) == (False, None)
        both(lambda dc: dc.get_coord(data=np.arange(3.0), units=text))
        both(
            lambda dc: dc.get_coord(data=np.arange(3.0), units=text).convert_units("K")
        )

    @pytest.mark.parametrize("text", ["", "dimensionless", "m/m", "%/%"])
    def test_empty_and_dimensionless(self, text):
        """No units and dimensionless units answer as dascore's."""
        answered, wrong = check("spelled", [(text,)])
        assert answered == 1 and not wrong, wrong
        both(lambda dc: dc.get_coord(data=np.arange(3.0), units=text).unit_str)

    @pytest.mark.parametrize("text", MALFORMED)
    def test_malformed_strings_raise_dascores_errors(self, text):
        """The core leaves a string pint refuses, which raises as in dascore."""
        assert _engine.units_core("spelled", text) == (False, None)
        both(lambda dc: dc.get_coord(data=np.arange(3.0), units="m").set_units(text))
        both(
            lambda dc: dc.get_coord(data=np.arange(3.0), units="m").convert_units(text)
        )

    @pytest.mark.parametrize(
        ("first", "then"),
        [
            ("milliarcseconds", "mas"),
            ("kilometer_per_seconds", "kps"),
            ("kmps", "kilometer_per_second"),
        ],
    )
    def test_units_a_parse_replaces(self, first, then):
        """Reading a prefixed name, pint makes a prefixed unit over the unit
        it defines by that name; the core leaves that unit to dascore.
        """
        du.get_quantity(first)
        assert _engine.units_core("spelled", then) == (False, None)
        both(lambda dc: dc.get_coord(data=np.arange(3.0), units=then).unit_str)

    @pytest.mark.parametrize("text", ["strain", "ϵ", "strains", "ε**1.0"])
    def test_stale_root_units_are_left_to_dascore(self, text):
        """Strain's simplest units are dimensionless where pint built the
        registry from an empty disk cache and strain otherwise; the core
        leaves them to dascore.
        """
        assert check("simplest", [(text,)]) == (0, [])
        both(lambda dc: dc.get_coord(data=np.arange(3.0), units=text).simplify_units())

    @pytest.mark.parametrize(
        "text", ["g**-1000", "kg**-200", "s/kg**1000", "m**((-2)**127)"]
    )
    def test_overflows_are_left_to_dascore(self, text):
        """Units pint cannot take to base units, a scale past a float's range,
        or an exponent past the core's ints, are left to dascore.
        """
        assert check("simplest", [(text,)]) == (0, [])
        assert check("simplest", [("kg**-100",)]) == (1, [])

    @pytest.mark.parametrize("text", ["m (1e-9)", "m (3)", "strain (1e-9)"])
    def test_bracketed_factors_warn_as_dascore(self, text):
        """A bracketed number is left to dascore, which warns about it."""
        assert _engine.units_core("spelled", text) == (False, None)

        def made(dc):
            du._str_to_quant.cache_clear()  # it warns once a session
            return dc.get_coord(data=np.arange(3.0), units=text)

        both(made)


class TestExpressions:
    """Seeded random products, quotients and powers."""

    texts = TEXTS

    @pytest.mark.parametrize("op", ["spelled", "simplest"])
    def test_one_string(self, op):
        """Spellings and simplest units are dascore's."""
        answered, wrong = check(op, [(t,) for t in self.texts])
        assert not wrong, wrong[:5]
        assert answered > 0.8 * len(self.texts)

    def test_matched(self):
        """units_match is dascore's, None and "" among the units."""
        rng = random.Random(1)
        others = [*self.texts, *POOL, None, ""]
        pairs = [(rng.choice(others), rng.choice(others)) for _ in range(1500)]
        answered, wrong = check("matched", pairs)
        assert not wrong, wrong[:5]
        assert answered > 0.7 * len(pairs)

    def test_factors(self):
        """Factors between units of one dimension are pint's, bit for bit."""
        rng = random.Random(2)
        groups = {}
        for text in [*self.texts, *POOL]:
            if (found := dims(text)) is not None:
                groups.setdefault(found, []).append(text)
        pairs = [(rng.choice(g), rng.choice(g)) for g in groups.values() for _ in g]
        pairs += [("ft", "m"), ("ft**2", "m**2"), ("km/ft", "dimensionless")]
        pairs += [("mm*km", "m**2"), ("m", "s"), ("m", None), (None, "m")]
        answered, wrong = check("factors", pairs)
        assert not wrong, wrong[:5]
        assert answered > 0.6 * len(pairs)

    def test_numbers(self):
        """A number before the units, however it is written."""
        numbers = ["10", "0.001", "1e3", "1.5e-9", "2E+2", "1e-05", "3e0", "1e300"]
        held = [(f"{n}{unit}",) for n in numbers for unit in (" m", "*km", "/s", "")]
        ones = [("1e0 m", "ft"), ("10e-1*m", "m"), ("1E+0/s", "Hz")]
        for op, asked in (("simplest", held), ("factors", ones), ("matched", ones)):
            answered, wrong = check(op, asked)
            assert not wrong, wrong[:5]
            assert answered > 0.8 * len(asked), op


class TestFiles:
    """The unit strings of the test data files."""

    def test_file_unit_strings(self, monkeypatch):
        """Each unit string dascore reads from a data file the core answers
        as dascore does, or leaves to it.
        """
        seen = set()
        parse = du._str_to_quant

        def recorded(text):
            if isinstance(text, str):
                seen.add(text)
            return parse(text)

        monkeypatch.setattr(du, "_str_to_quant", recorded)
        for name in sorted(fetcher.registry):
            try:
                dascore.scan(fetch(name))
            except Exception:  # a file dascore cannot scan has no units here
                continue
        monkeypatch.undo()
        answered, wrong = check("spelled", [(s,) for s in sorted(seen)])
        assert not wrong, wrong[:5]
        assert seen and answered >= 0.8 * len(seen)


class TestPublic:
    """Public calls that read units give dascore's results."""

    @pytest.mark.parametrize("text", COMMON[::3])
    def test_get_coord(self, text):
        """A coordinate's units."""
        both(lambda dc: dc.get_coord(data=np.arange(4.0), units=text))

    @pytest.mark.parametrize(
        ("own", "to"),
        [
            ("ft", "m"),
            ("ft**2", "m**2"),
            ("km/ft", "dimensionless"),
            ("mm*km", "m**2"),
            ("m/s", "km/hour"),
            ("m", "10 m"),
            ("m", "s"),
            ("m", None),
            ("degC", "K"),
            ("K", "degC"),
            ("min", "s"),
            ("s", "ms"),
        ],
    )
    def test_convert_units(self, own, to):
        """A conversion: the values, step and units."""

        def converted(dc):
            coord = dc.get_coord(start=1, stop=10, step=1, units=own)
            labels = dc.get_coord(data=np.arange(4), units=own)
            return coord.convert_units(to), labels.convert_units(to)

        both(converted)

    @pytest.mark.parametrize("own", ["km/ms", "g", "ft**2/min", "MB", None, "PI"])
    def test_simplify_and_set_units(self, own):
        """Simplest units, and units set over others."""
        both(lambda dc: dc.get_coord(data=np.arange(4.0), units=own).simplify_units())
        both(lambda dc: dc.get_coord(data=np.arange(4.0), units=own).set_units("m"))


# a session's own process for one library: `made` of it, then `change`,
# then what `use` gives of it
APART = """
import warnings; warnings.simplefilter("ignore")
import numpy as np
import dascore.units as du
import dasrust
import {lib} as dc
ureg = du.get_registry()
made = {make}
{change}
try:
    print(repr({use}))
except Exception as error:
    print(repr(error))
"""


def apart(make: str = "None", change: str = "", use: str = "made") -> list[str]:
    """The answers of dasrust and of dascore, each from a process of its own."""
    out = []
    for lib in ("dasrust", "dascore"):
        script = APART.format(lib=lib, make=make, change=change, use=use)
        done = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        out.append(done.stdout.strip())
    return out


def coord_of(units, data="[1.0, 2.0]") -> str:
    """The text of a coordinate in these units, for `apart`."""
    return f"dc.get_coord(data=np.array({data}), units={units!r})"


# units whose spelling reads back as other units: a few named, then a
# seeded sample of the core's answers for every name under every prefix
OTHERWISE = [
    *("nmile", "femtometer", "minch", "yday", "aamu", "mm*km", "m/m", "m**2.0"),
    *("quectopercent", "Mpercent", "Tjulian_year", "centipercent", "cpermille"),
    *("cspeed_of_light", "dametric_ton", "datonne", "decipermille", "kgram_force"),
    *("millicc", "millicircular_mil", "millicmil", "nanomi", "picoc", "picok_B"),
    *("picometric_ton", "quectotonne", "ronnapercent", "terad", "terapercent"),
    *("upercent", "u\N{PER MILLE SIGN}"),
]


class TestEquality:
    """Patches, their metadata and coordinates are equal in the same units."""

    UNITS = (None, "m", "ft", "100 cm", "meter", "degC", "m*s", "s*m")

    def test_transpose(self):
        """The dimensions' order counts, where the data are alike too."""

        def compared(dc):
            coords = {"x": np.arange(3.0), "y": np.arange(3.0)}
            one = dc.Patch(np.ones((3, 3)), coords, ("x", "y"))
            two = one.transpose()
            metas = [dc.PatchMeta(coords=p.coords, dtype=p.dtype) for p in (one, two)]
            same = [one == two, one.equals(two), one.equals(two, close=True)]
            return [*same, metas[0] == metas[1], one == two.transpose()]

        assert both(compared).value == [False, False, False, False, True]

    @pytest.mark.parametrize("first", UNITS)
    @pytest.mark.parametrize("second", UNITS)
    def test_units_of_labels(self, first, second):
        """Of a dimension, or of what rides it, but not of a private one."""

        def compared(dc, name):
            made = []
            for units in (first, second):
                labels = dc.get_coord(data=np.arange(5.0), units=units)
                coords = {"distance": np.arange(5.0), "depth": ("distance", np.ones(5))}
                coords |= {name: labels if name == "distance" else ("distance", labels)}
                made.append(dc.Patch(np.arange(5.0), coords, ("distance",)))
            one, two = made
            metas = [dc.PatchMeta(coords=p.coords, dtype=p.dtype) for p in made]
            return [
                *(one == two, one.equals(two), one.equals(two, close=True)),
                *(one.coords == two.coords, one.coords.equals(two.coords)),
                metas[0] == metas[1],
            ]

        for name in ("distance", "depth"):
            same = both(compared, name).value
            matched = du.units_match(first, second)
            assert same == [matched] * 6
        assert both(compared, "_hidden").value == [True] * 6

    @pytest.mark.parametrize(
        "first, second, same", [("nmile", "nmi", False), ("2 m", "2.0 m", True)]
    )
    def test_units_compared_as_text(self, first, second, same):
        """Where dascore compares the quantities (docs/deviations.md)."""

        def equal(dc):
            one, two = (
                dc.get_coord(data=np.arange(4.0), units=u) for u in (first, second)
            )
            patches = [dc.Patch(np.arange(4.0), {"x": x}, ("x",)) for x in (one, two)]
            return patches[0] == patches[1]

        assert (equal(dascore), equal(dasrust)) == (same, not same)

    @pytest.mark.parametrize("units", [None, "ft", "m"])
    def test_sums_take_a_missing_unit_for_any(self, units):
        """An operator converts, or lets the labels without units match."""

        def summed(dc):
            coords = {"distance": np.arange(5.0)}
            patch = dc.Patch(np.arange(5.0), coords, ("distance",))
            return patch.set_units(distance="m") + patch.set_units(distance=units)

        both(summed)


class TestHeld:
    """A coordinate's units are what dascore reads the units argument as,
    which its spelling may read back otherwise: `nmile` (nanomile) is
    spelled `nmi` (nautical mile).
    """

    @pytest.mark.parametrize("text", OTHERWISE)
    def test_units_read_from_what_was_given(self, text):
        """The quantity, a conversion, the simplest units and the units
        set again.
        """
        answered, spelled = _engine.units_core("spelled", text)
        assert answered
        try:
            back = du.get_quantity(spelled)
        except pint.errors.PintError:
            back = None
        assert back is None or not same_quantity(du.get_quantity(text), back)

        def read(dc):
            coord = dc.get_coord(data=np.array([1.0, 2.0]), units=text)
            simplest = dc.get_coord(data=np.array([1.0, 2.0]), units=text)
            return (
                repr(coord.units),
                coord.convert_units("m"),
                coord.convert_units("dimensionless"),
                simplest.simplify_units(),
                coord.set_units(text),
            )

        both(read)

    def test_a_quantity_and_a_pickle_keep_them(self):
        """A quantity given as units, a pickled coordinate, and a dascore
        coordinate converted keep the units dascore holds.
        """
        quantity = du.get_quantity("nmile")
        both(
            lambda dc: dc.get_coord(data=np.array([1.0]), units=quantity).convert_units(
                "m"
            )
        )
        coord = dasrust.get_coord(data=np.array([1.0]), units="nmile")
        again = pickle.loads(pickle.dumps(coord))
        assert repr(again.units) == repr(du.get_quantity("nmile"))
        coords = {"x": dascore.get_coord(data=np.arange(2.0), units="nmile")}
        theirs = dascore.Patch(data=np.zeros(2), coords=coords, dims=("x",))
        ours = _engine.from_dascore(theirs)
        assert isinstance(ours.get_coord("x"), dasrust.core.coords.NumericCoord)
        assert repr(ours.get_coord("x").units) == repr(theirs.get_coord("x").units)

    @pytest.mark.parametrize(
        "units",
        [
            ("nmile", "nmi"),
            ("nmi", "nmile", "nmi"),
            ("m", "m", "km", "m"),
            ("m", "m", None),
            (None, None, "m"),
            ("m", "meter", "metre"),
        ],
    )
    def test_coordinates_joined(self, units):
        """Joined coordinates have one units where the quantities are one,
        however they are spelled and in whatever order they come.
        """

        def joined(dc):
            coords = [
                dc.get_coord(data=np.arange(2.0) + 2 * i, units=u)
                for i, u in enumerate(units)
            ]
            return dc.core.coords.concat_coords(*coords)

        both(joined)

    def test_one_quantity_is_hashed_once(self):
        """A quantity is slow to hash: a string's is hashed when it is first
        read, and once where coordinates are joined.
        """

        def hashed(call):
            """How often pint hashed a quantity in a call."""
            calls = []

            def seen(frame, event, _):
                code = frame.f_code
                if (event, code.co_name) == ("call", "__hash__"):
                    calls.append("quantity" in code.co_filename)

            before = sys.getprofile()
            sys.setprofile(seen)
            try:
                call()
            finally:
                sys.setprofile(before)
            return sum(calls)

        def made(i=0):
            data = np.arange(2.0) + 2 * i
            return dasrust.get_coord(data=data, units="microfurlong")

        made()
        assert hashed(made) == 0
        coords = [made(i) for i in range(5)]
        assert hashed(lambda: dasrust.concat_coords(*coords)) == 1

    def test_a_string_read_anew(self):
        """A string that dascore reads as other units, once its cache is
        cleared, is read so.
        """
        change = """
ureg.define("@alias meter = nmile")
du._str_to_quant.cache_clear()
"""
        use = f"repr({coord_of('cm')}.convert_units('nmile').units)"
        ours, theirs = apart(coord_of("nmile"), change, use)
        assert ours == theirs


class TestKept:
    """A coordinate's units keep what they were made as, through a change
    to dascore's registry, a copy of dascore's twin, and a concatenation,
    each in its own process.
    """

    @pytest.mark.parametrize(
        ("units", "change"),
        [
            ("nmile", 'ureg.define("@alias meter = nmile")'),
            ("nmi", 'ureg.define("nmi = 2 * meter")'),
            ("km", 'ureg.define("km = 2 * meter")'),
        ],
    )
    def test_through_a_registry_change(self, units, change):
        """Units made before a change convert as made, and index as made."""
        for use in [
            "(made.convert_units('m').values.tolist(), repr(made.units))",
            "made[[0]].convert_units('m').values.tolist()",
        ]:
            ours, theirs = apart(coord_of(units), change, use)
            assert ours == theirs

    @pytest.mark.parametrize(
        "use",
        [
            "made.model_copy().convert_units('m').values.tolist()",
            "pickle.loads(pickle.dumps(made)).convert_units('m').values.tolist()",
            "pickle.loads(pickle.dumps(made.model_copy())).convert_units('m').values.tolist()",
        ],
    )
    def test_read_after_a_change_through_a_copy(self, use):
        """Units read after a change keep their quantity through a copy and
        a pickle.
        """
        change = 'import pickle; ureg.define("nmile = 2 * meter")'
        use = use.replace("made", coord_of("nmile"))
        ours, theirs = apart(change=change, use=use)
        assert ours == theirs

    def test_each_as_made(self):
        """Every quantity a unit string was made as is kept as dascore keeps
        it through a change: magnitude, names, exponents,
        their types and their order.
        """
        texts = [t for t in [*COMMON, *OTHERWISE, *TEXTS[:300]] if dims(t) is not None]
        make = f"[dc.get_coord(data=np.array([1.0]), units=u) for u in {texts!r}]"
        items = "[(k, type(e), e) for k, e in q.unit_items()]"
        each = f"(type(q.magnitude), q.magnitude, {items})"
        use = f"[(lambda q: {each})(c.units) for c in made]"
        ours, theirs = apart(make, 'ureg.define("@alias meter = zzmeter")', use)
        assert ours == theirs

    @pytest.mark.parametrize(
        "use",
        [
            "made.model_copy().convert_units('m').values.tolist()",
            "repr(made.model_copy().units)",
            "dc.get_coord(**made.model_dump()).convert_units('m').values.tolist()",
        ],
    )
    def test_through_the_twin(self, use):
        """A copy of dascore's twin keeps the units, and a dump spells them."""
        ours, theirs = apart(coord_of("nmile"), use=use)
        assert ours == theirs

    @pytest.mark.parametrize(
        "pair",
        [
            ("nmile", "nmi"),
            ("nmi", "nmile"),
            ("nmile", "nmile"),
            ("mm*km", "m**2"),
            ("kHz", "1/ms"),
            ("km", "1000 m"),
            ("m", "meter"),
            (None, "m"),
            ("m", "s"),
        ],
    )
    def test_through_a_concatenation(self, pair):
        """Units concatenate where dascore's quantities of them are one,
        the first coordinate's kept.
        """
        make = f"({coord_of(pair[0])}, {coord_of(pair[1], '[3.0, 4.0]')})"
        joined = "(lambda c: (c.unit_str, repr(c.units), c.values.tolist()))"
        for use in [
            f"{joined}(dc.core.coords.concat_coords(*made))",
            f"{joined}(dc.get_coord(segments=made))",
        ]:
            ours, theirs = apart(make, use=use)
            assert ours == theirs

    @pytest.mark.parametrize(
        "make",
        [
            f"({coord_of('m**200')}, {coord_of('m**200', '[3.0, 4.0]')})",
            f"(lambda c: (c[:1], c[1:]))({coord_of('m**200')})",
        ],
    )
    def test_a_concatenation_hashes_after_a_change(self, make):
        """Units one by spelling or by allocation are hashed for dascore's
        set where the registry has changed since: overflowing in cgs.
        """
        change = 'ureg.default_system = "cgs"'
        for use in [
            "dc.core.coords.concat_coords(*made).unit_str",
            "dc.get_coord(segments=made).unit_str",
        ]:
            ours, theirs = apart(make, change, use)
            assert ours == theirs


class TestOverflow:
    """Units whose base units overflow a float raise dascore's error as a
    coordinate is made in them, in its own process.
    """

    @pytest.mark.parametrize(
        "units",
        [
            "kg**-200",
            "kg**-103",
            "Qm**11",
            "g**200",
            "10 kg**-200",
            "kg**-102",
            "Qm**10",
        ],
    )
    def test_made(self, units):
        """The model of dascore hashes the quantity, converting it to base units."""
        ours, theirs = apart(use=f"{coord_of(units)}.unit_str")
        assert ours == theirs

    def test_each_power(self):
        """Each unit of the pool to powers about where a float overflows."""

        def made(dc, units):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return dc.get_coord(data=np.array([1.0]), units=units).unit_str
            except (OverflowError, ValueError, TypeError) as error:
                return repr(error)

        powers = (-310, -200, -103, -102, -50, 50, 102, 103, 200, 310)
        for units in [f"{u}**{e}" for u in POOL for e in powers]:
            assert made(dasrust, units) == made(dascore, units), units

    def test_a_quantity_with_no_hash(self):
        """An array magnitude is refused as dascore's model refuses it."""

        def refused(dc):
            units = du.get_registry().Quantity(np.array([1.0, 2.0]), "m")
            with pytest.raises(ValidationError) as error:
                dc.get_coord(data=np.array([1.0]), units=units)
            return [e["msg"] for e in error.value.errors()]

        assert refused(dasrust) == refused(dascore)

    def test_made_after_a_base_unit_change(self):
        """The base units it rests on are followed."""
        change = (
            'ureg.get_name("qm"); '
            'ureg.get_system("mks").base_units["meter"] = {"quectometer": 1}'
        )
        ours, theirs = apart(change=change, use=f"{coord_of('m**11')}.unit_str")
        assert ours == theirs

    def test_set_and_converted(self):
        """Set over others, and as a conversion's target."""
        for use in [
            f"{coord_of('m')}.set_units('kg**-200').unit_str",
            f"{coord_of('kg**-100')}.convert_units('kg**-200').unit_str",
        ]:
            ours, theirs = apart(use=use)
            assert ours == theirs


def same_quantity(a, b) -> bool:
    """The same magnitude and units, of one type each and in one order."""

    def key(q):
        items = [(k, type(e), e) for k, e in q.unit_items()]
        return type(q.magnitude), q.magnitude, items

    return key(a) == key(b)
