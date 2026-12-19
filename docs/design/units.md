# Units in Rust

dascore reads every unit string through pint: a coordinate's units, a file's data and coordinate units, a conversion's factors. Each read is a pint parse, a pint quantity and a printed string, and a file with many channels reads many. The units core (`crates/dasrust-core/src/units/`) answers the common cases in Rust and gives dascore's results exactly. pint still answers everything else.

## 1. What the core answers

Four answers, each for unit strings (a Python `str`, or None for no units):

| answer | dascore's call | used by |
|---|---|---|
| `spelled(text)` | `get_quantity_str(get_quantity(text))` | `edge::units`: coordinate units, `get_coord`/`set_units`/`convert_units` targets, and the readers' units callback |
| `matched(a, b)` | `units_match(a, b)` | `set_units`, `convert_units` (the coordinate's own unit string against the argument) |
| `factors(from, to)` | `conversion_factors(from, to)` | `convert_units`, and its step |
| `simplest(text)` | `get_factor_and_unit(text, simplify=True)[1]` | `simplify_units` |

Each answer is None where the core leaves the string to dascore, and the caller then asks dascore as before. That happens for any string outside the subset the core reads (§3), a unit pint would warn about or that is not plain multiplicative (offset temperatures, logarithmic units), a magnitude other than one (`"10 m"`), and anything that makes pint or dascore raise. A unit or quantity object, bytes, or any value other than `str` and None also goes to dascore. Leaving a case costs only speed. The contract is that every answer the core gives is dascore's.

`convert_units` now asks for the factors once, from the core or from `dascore.units.conversion_factors`, and applies them as dascore's `convert_units` does, `(x * mult1 + add) * mult2`, with Python's operators on the values it converts. The factors keep pint's types, so an int stays an int.

The other places that use units stay on pint for now: `edge::bound` and request values, whose input is a quantity; `edge::quantity` (the coordinate's `units` property); `typed.rs`; the readers' quantities; and the spool's `is_data_size`, `get_byte_count`, `is_percent` and report conversions. They take quantities, or return them, and come next (lane L5).

## 2. The releases it follows

The core's table is generated from pint 0.26.2, the latest release on PyPI on 2026-12-19, as dascore 1.0.0b1's `get_registry` builds the registry. The core also follows dascore's spelling rules, so it answers only while the installed pint is 0.26.2 **and** dascore is the pinned release. This is checked once at import, after the readers' pin check (`units::check` in `dasrust-py`). Under any other release every call goes to dascore, silently: the readers' warning about another dascore is the only one. pint is not pinned in `pyproject.toml`. When pint moves, regenerate the table under the new release (`scripts/units_table.py`), and the gate moves with it.

The core assumes the C locale for numbers, as dascore's `{:n}` exponents print there. It does not follow units defined at run time on dascore's registry: a string naming a new unit is unknown to the core and goes to pint, but a new prefix or alias that changes how a known string reads is not seen.

## 3. How pint reads a string, and what the core does

The core is a port of pint's pipeline over a declared subset, and it declines everything outside the subset.

1. **Preprocessing.** pint's registry preprocessors run first, in order: `×`→`*`, `‰`→` permille `, `%`→` percent `, then dascore's temperature rewrite. Then come pint's string rewrites: `,` deleted, ` per `→`/`, the `squared`/`cubed`/`square`/`sq` words, a number touching a name, superscript exponents → `**(n)`, `·`/`⋅`→`*`, `^`→`**`. The core applies the rewrites it can do exactly (` per `, superscripts, `·`, `^`). It declines any string with a comma, one of the power words, a number touching a name or a `.`, superscript decimals or fractions, or text the temperature rewrite could match (`°` anywhere, or `deg`/`Deg` followed by `C` or `F`). It also declines a bracketed number (`"m (1e-9)"`), which dascore warns about once per string.
2. **Tokens.** These are Python's `tokenize` tokens. The core reads names (ASCII letters, digits and `_`, plus the non-ASCII letters the registry's names use), numbers (`[0-9]+(\.[0-9]+)?`, no leading zero), `* / ** - ( )` and spaces. It declines `+`, `//`, tabs and other characters, strings over 256 bytes, and a number followed by `(`. The last makes pint's two tokenizers, with and without `uncertainties`, agree on everything the core reads.
3. **Tree.** This is pint's `build_eval_tree`, priorities and quirks included. For example, a `(` after an operand multiplies without a priority check, so `m/s (Hz)` is `m/(s·Hz)` while `m/s Hz` is `(m/s)·Hz`.
4. **Names.** This is pint's `get_name`: the key, else every prefix × unit × suffix reading. The core declines a word with no reading, a word with more than one (pint logs a warning), a reading that makes a new prefixed unit under a name pint defines already, and a reading whose prefixed symbol pint would look up twice.
5. **Arithmetic.** This is Quantity arithmetic with Python's numbers, which keep pint's int and float types (`m/s` has magnitude `1.0`, `m` has `1`), and ordered unit containers that drop a term only on a product or quotient.
6. **Spelling.** This is pint's `~` format: symbols; the numerator, then each denominator term divided out, each part sorted by canonical name; exponents by `{:n}`; `""` for no units, which dascore makes `"dimensionless"`. dascore's exact form is used where `{:n}` would round an exponent: container order, `symbol ** exponent` with Python's `repr`, joined with ` * `. `num.rs` prints floats as Python does.
7. **Factors.** First the dimensionality check, which declines fractional dimension exponents rather than port `_clean_exponent`. Then pint's `_get_root_units` of `from / to`: each scale is gathered into a numerator or denominator keyed by Python equality, pint's cancelling loop runs, and the product is taken in pint's order with Python's `**`. The table keeps each definition's scale and reference as pint holds them, so a chain such as foot → yard/3 → 0.9144 m replays exactly: `ft` → `m` is `0.30479999999999996`.
8. **Simplest units.** Root units, then the default system's base units (`gram` → `kilogram`). The result is read back as dascore reads it, and the core declines where it cannot.

## 4. The table

`scripts/units_table.py` writes `crates/dasrust-core/src/units/table.rs` from the registry dascore builds, made without pint's disk cache. The table holds:

- each definition with its name, symbol, scale (the int or float pint computed), whether it is a base unit, whether the core reads it (multiplicative all the way down, and no `delta_` unit), and its reference;
- the sorted keys (names, symbols and aliases);
- the prefixes and their keys in pint's order, and the plural suffixes;
- the dimensions;
- the mks base units;
- the non-ASCII name letters.

The generator first checks that the registry is built as the core reads one: the preprocessors, the `~` format, the sort, case sensitivity, float numbers and the suffixes. It refuses otherwise. A prefixed unit that a parse added to the registry is left out, recognised by its converter being a prefix's. `tests/guards/test_units_table.py` regenerates the table in its own process and compares it with the checked-in one, skipped unless pint and dascore are the releases it names.

## 5. Crate survey

No crate reads pint's grammar or gives pint's floats:

- `uom`, `dimensioned`, `simple-si-units` and `units` fix units as types at compile time and cannot read unit strings at run time.
- `runits` (a table taken from pint) holds exponents as `i8` over a fixed seven-dimension array. That leaves no named dimensionless units (strain, radian, count) and no fractional powers. It has no printer in pint's spelling. It keeps one float factor per unit, not pint's chain, so its compound factors are not pint's floats. It has no dascore definitions and keeps no container order.
- `rink-core` follows GNU units' definitions and grammar, `fend-core` its own calculator's, and `ucum` UCUM's. `unit-conversions` and `measurements` hold fixed conversions.
- `regex` has no lookaround, which pint's and dascore's patterns use. `fancy-regex` has it, but a port of the few patterns is smaller and exact for the subset.
- Float printing needs no crate. Rust's `{:e}` gives the shortest round-trip digits and `{:.Ne}` correct rounding, laid out as Python lays them out.

The lexer, tree, evaluator, printer and factor chain are therefore written here, and the table is generated.

## 6. Where dasrust's answers differ

dascore caches two of these answers in ways that depend on what the session asked before, and so does pint. The core gives each call the answer dascore gives on a session's first call (`docs/deviations.md`, "Units"):

- Conversion factors come from caches keyed by value. dascore's `_get_conversion_factors` is keyed by quantities, which compare by value. pint's root-unit and conversion caches are keyed by unit containers, which ignore order, and the quotient `from / to` of two conversions can be one container. A conversion can therefore get the factors of an earlier conversion of equal units, which may differ in the last place, or be an int where a float would come.
- Exact spellings come from a cache keyed by unit. `_unit_to_str` is keyed by unit, which ignores container order, so for units with a rounded exponent (printed in container order) the first order a session spells wins.

## 7. Tests

- `tests/core/test_units.py` compares each answer the core gives, through the engine's `units_core` hook, with dascore's first call (caches emptied). The call must neither warn nor log, and factors are compared bit for bit, with ints kept apart from floats. Its cases:
  - every unit key, bare, plural and under every prefix;
  - the strings files and users give, all of which the core must answer;
  - seeded random products, quotients and powers, for all four answers;
  - every unit string dascore reads from the test data files;
  - temperatures, percent, data sizes, the empty string and dimensionless units;
  - malformed strings, which the core leaves and which raise dascore's errors;
  - bracketed factors, which warn as in dascore;
  - the public calls, through `both`;
  - the gate, under the pins and under another pint or dascore, each in its own process.
- Each test also requires a share of the cases to be answered, so a core that declined everything would fail.
- `crates/dasrust-core/src/units/*` unit tests cover Python's number formats, pint's precedence and the factor chain.

## 8. Speed

These were measured on the shared box under the load of other agents' builds and tests: a one-minute load of 5 to 6, so without the bench's idle wait (`DASRUST_BENCH_ANYWAY=1`). `OMP_NUM_THREADS=1`; before is main at 0856024.

| call, 1,000 times | before | after |
|---|---|---|
| `set_units` with unit strings the session has not seen (a file's worth of channel units, each distinct, such as `kHz/mV`) | 158 ms | 6.9 ms |
| `set_units` with five strings dascore's caches already hold | 2.7 ms | 1.2 ms |
| `simplify_units` of coordinates in such units | 415 ms | 25.5 ms |

The ledger rows that build or read coordinates with units barely move, at the default threads and at one. These rows are `get_example_patch`, `CoordManager.update`, `Patch(data, coords={3 arrays}, dims)`, `select(time=...)` on the example patch, and the scan and read rows of DASDAE, PRODML, Febus, Terra15, OptoDAS, TDMS, SEG-Y and SAC. A reader parses each distinct string once a file, and dascore's caches already answered repeats quickly. In one paired run, dasrust's ratio to dascore stayed within 0.02 of before on every row but one. The exception is PRODML's read at one thread, 0.35x before and 0.38x after, where dascore's own time fell 12%. dasrust's absolute times stayed within 1.05x of before on every row but Febus's scan at the default threads, at 1.06x, where dascore's own time rose 4%. Rerunning the noisiest rows at a load of 10 moved them by up to 15% either way, so neither difference is a measured slowdown.
