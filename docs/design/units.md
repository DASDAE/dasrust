# Units in Rust

dascore reads every unit string through pint. The Rust API has no pint, so the units core (`crates/dasrust-core/src/units/`) reads them there, from a table of dascore's registry, and gives dascore's results exactly. In the Python package pint, which dascore brings, answers through dascore's own helpers.

## 1. What the core answers

Four answers, each for unit strings (None for no units), and a few the Rust API makes of them (`joined`, `frequency`, `encoded`, the bounds of `bounds.rs`):

| answer | dascore's call |
|---|---|
| `spelled(text)` | `get_quantity_str(get_quantity(text))` |
| `matched(a, b)` | `units_match(a, b)` |
| `factors(from, to)` | `conversion_factors(from, to)` |
| `simplest(text)` | `get_factor_and_unit(text, simplify=True)[1]` |

Each answer is None where the core declines the string: any outside the subset it reads (§3), a unit pint would warn about or that is not plain multiplicative (offset temperatures, logarithmic units), a magnitude other than one (`"10 m"`), and anything that makes pint or dascore raise. The contract is that every answer the core gives is dascore's.

## 2. The units of a coordinate in the Python package

A coordinate keeps the spelling as its unit string, and dascore keeps the quantity the units argument reads as. Not every spelling reads back as that quantity: `nmile` (nanomile) is spelled `nmi` (nautical mile), `mm*km` reads back as `km*mm`, and `m/m` (magnitude 1.0) as `dimensionless` (magnitude 1). So `edge::units` holds the quantity beside the spelling (`units.rs` in `dasrust-py`), keyed by the spelling's allocation, which every coordinate made from it shares. The coordinate's `units` are that quantity, or dascore's reading of the string where none is held, as for a string of the spool's index. A pickle takes the quantity along where the spelling does not read back as it.

As dascore's model does, `edge::units` hashes the quantity it is given, which raises `OverflowError` where a scale overflows a float (`kg**-200`), and refuses one with no hash, such as an array magnitude. `concat_coords`, `get_coord(segments=...)` and a spool's merge ask, as dascore does, whether the quantities of the inputs' units fall in one set.

## 3. How pint reads a string, and what the core does

The core is a port of pint's pipeline over a declared subset, and it declines everything outside the subset.

1. **Preprocessing.** pint's registry preprocessors run first, in order: `×`→`*`, `‰`→` permille `, `%`→` percent `, then dascore's temperature rewrite. Then come pint's string rewrites: `,` deleted, ` per `→`/`, the `squared`/`cubed`/`square`/`sq` words, a number touching a name, superscript exponents → `**(n)`, `·`/`⋅`→`*`, `^`→`**`. The core applies the rewrites it can do exactly (` per `, superscripts, `·`, `^`). It declines any string with a comma, one of the power words, a number touching a name or a `.`, superscript decimals or fractions, or text the temperature rewrite could match (`°` anywhere, or `deg`/`Deg` followed by `C` or `F`). It also declines a bracketed number (`"m (1e-9)"`), which dascore warns about once per string.
2. **Tokens.** These are Python's `tokenize` tokens. The core reads names (ASCII letters, digits and `_`, plus the non-ASCII letters the registry's names use), numbers (`[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?`, no leading zero, none past float64), `* / ** - ( )` and spaces. It declines `+`, `//`, tabs and other characters, strings over 256 bytes, and a number followed by `(`. The last makes pint's two tokenizers, with and without `uncertainties`, agree on everything the core reads.
3. **Tree.** This is pint's `build_eval_tree`, priorities and quirks included. For example, a `(` after an operand multiplies without a priority check, so `m/s (Hz)` is `m/(s·Hz)` while `m/s Hz` is `(m/s)·Hz`.
4. **Names.** This is pint's `get_name`: the key, else every prefix × unit × suffix reading. The core declines a word with no reading, a word with more than one (pint logs a warning), a reading that makes a new prefixed unit under a name pint defines already, and a reading whose prefixed symbol pint would look up twice. It also leaves to pint the two units whose names are a prefix's and another unit's, `milliarcsecond` and `kilometer_per_second`, and the units defined through them: pint's parse of the prefixed word (`milliarcseconds`) writes its own prefixed unit over the definition for the rest of the session, which changes how `mas` and `kps` spell.
5. **Arithmetic.** This is Quantity arithmetic with Python's numbers, which keep pint's int and float types (`m/s` has magnitude `1.0`, `m` has `1`), and ordered unit containers that drop a term only on a product or quotient.
6. **Spelling.** This is pint's `~` format: symbols; the numerator, then each denominator term divided out, each part sorted by canonical name; exponents by `{:n}`; `""` for no units, which dascore makes `"dimensionless"`. dascore's exact form is used where `{:n}` would round an exponent: container order, `symbol ** exponent` with Python's `repr`, joined with ` * `. `num.rs` prints floats as Python does.
7. **Factors.** First the dimensionality check, which declines fractional dimension exponents rather than port `_clean_exponent`. Then pint's `_get_root_units` of `from / to`: each scale is gathered into a numerator or denominator keyed by Python equality, pint's cancelling loop runs, and the product is taken in pint's order with Python's `**`. The table keeps each definition's scale and reference as pint holds them, so a chain such as foot → yard/3 → 0.9144 m replays exactly: `ft` → `m` is `0.30479999999999996`.
8. **Simplest units.** Root units, then the default system's base units (`gram` → `kilogram`), with pint's conversion of the root factor and of the magnitude to them: the core declines where either overflows a float (`g**-1000`, `kg**-200`), where pint raises. The result is read back as dascore reads it, and the core declines where it cannot. It also declines the root units a registry built from an empty disk cache holds stale (`STALE`): pint caches strain's root units as none while dascore builds the registry, so a session that started without the disk cache simplifies `strain` to `dimensionless`, and one that started with it to `ϵ`. pint answers as the session holds them.

## 4. The table

`scripts/units_table.py` writes `crates/dasrust-core/src/units/table.rs` from the registry dascore builds, made without pint's disk cache. The table holds:

- each definition with its name, symbol, scale (the int or float pint computed), whether it is a base unit, whether the core reads it (multiplicative all the way down, and no `delta_` unit), and its reference;
- the sorted keys (names, symbols and aliases);
- the prefixes and their keys in pint's order, and the plural suffixes;
- the dimensions;
- the mks base units;
- the non-ASCII name letters.

The table is of pint 0.26.2 and dascore 1.0.0b1, as its first line says. It also holds the root units a registry built from an empty disk cache holds stale (`STALE`), found by comparing pint's cache after the build with root units computed afresh.

The generator builds the registry as dascore does, with pint's disk cache in an empty folder of its own, so the table does not depend on the machine's cache. It first checks that the registry is built as the core reads one: the preprocessors, the `~` format, the sort, case sensitivity, float numbers and the suffixes. It refuses otherwise. A prefixed unit that a parse added to the registry is left out, recognised as `get_name` makes one, so an alias of one is kept. `tests/guards/test_units_table.py` fails where the table's releases are not the pins of the `test` extra, and regenerates the table in its own process and compares it with the checked-in one where pint and dascore are those releases.

## 5. Crate survey

No crate reads pint's grammar or gives pint's floats:

- `uom`, `dimensioned`, `simple-si-units` and `units` fix units as types at compile time and cannot read unit strings at run time.
- `runits` (a table taken from pint) holds exponents as `i8` over a fixed seven-dimension array. That leaves no named dimensionless units (strain, radian, count) and no fractional powers. It has no printer in pint's spelling. It keeps one float factor per unit, not pint's chain, so its compound factors are not pint's floats. It has no dascore definitions and keeps no container order.
- `rink-core` follows GNU units' definitions and grammar, `fend-core` its own calculator's, and `ucum` UCUM's. `unit-conversions` and `measurements` hold fixed conversions.
- `regex` has no lookaround, which pint's and dascore's patterns use. `fancy-regex` has it, but a port of the few patterns is smaller and exact for the subset.
- Float printing needs no crate. Rust's `{:e}` gives the shortest round-trip digits and `{:.Ne}` correct rounding, laid out as Python lays them out.

The lexer, tree, evaluator, printer and factor chain are therefore written here, and the table is generated.

## 6. Tests

- `tests/core/test_units.py` compares each answer the core gives, through the engine's `units_core` hook, with dascore's first call. That call is made in two processes of their own (`tests/core/units_oracle.py`), one that built the registry with an empty pint disk cache and one that built it from the cache the first left, each restoring the registry and every cache as built before each question. The call must neither warn nor log, and factors are compared bit for bit, with ints kept apart from floats. Its cases are every unit key, bare, plural and under every prefix; the strings files and users give; seeded random products, quotients and powers; every unit string dascore reads from the test data files; and strings the core must decline. Each test requires a share of the cases to be answered, so a core that declined everything would fail.
- The same file compares the Python package's calls with dascore's: units made, set, converted and simplified; units whose spelling reads back otherwise, through a pickle, a copy, a change of dascore's registry and a concatenation; and units whose scales overflow.
- `crates/dasrust-core/src/units/*` unit tests cover Python's number formats, pint's precedence, the factor chain, overflow and the stale root units.

## 7. What pint costs the Python package

The core answered in the Python package too, until 2026-12, behind a check at each answer that dascore's registry was still the table's. One thread, best of several runs:

| | the core | pint | dascore |
|---|---|---|---|
| index a directory of 300 files | 44 ms | 44 ms | |
| list its 300 patches | 88 ms | 89 ms | |
| merge them | 6.2 ms | 8.2 ms | |
| `set_units`, strings seen before | 3.3 µs | 9.3 µs | 26 µs |
| `convert_units` | 11 µs | 34 µs | 146 µs |
| `set_units`, a string never seen before | 13 µs | 386 µs | 376 µs |

## 8. Known differences

- `get_coord(..., units="m/")` raises pint's `DefinitionSyntaxError`, where dascore's model wraps it in a `ValidationError`.
- Unit strings that pass through the spool's index or catalog, or units the engine makes from others, carry only the spelling, so `nmile` read back from them is nautical mile. The held units of §2 cover coordinates made from a units argument, a file's units, a pickle and a dascore coordinate.
