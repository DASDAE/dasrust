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

A coordinate keeps the spelling as its unit string, and dascore keeps the quantity the units argument reads as. Most spellings read back as that quantity, but some do not: `nmile` (nanomile) is spelled `nmi` (nautical mile), `mm*km` reads back as `km*mm`, and `m/m` (magnitude 1.0) as `dimensionless` (magnitude 1). The core says which (`spelling`). For those, `edge::units` holds the argument's text beside the spelling (`units/held.rs` in `dasrust-py`), keyed by the spelling's allocation, which every coordinate made from it shares. Units dascore's helpers read, where the core leaves them, are held as the quantity they read as, whatever the spelling. The coordinate's `units`, and the units `set_units`, `convert_units` and `simplify_units` convert from, are read from what is held. A pickle and a dascore coordinate converted keep it.

dascore's quantity keeps what the units meant when the coordinate was made, whatever the registry becomes, because pint keeps a quantity's units by name. A unit string the core read was read as the table reads it, so where dascore's registry now reads the string otherwise (an answer reading it is declined, §2), its quantity is made from the table's reading, by name (`units::quantity`). Where the registry still reads it as the table does, dascore reads it. A coordinate made again from another by indexing is given that quantity, and so is dascore's twin, which `model_copy`, `model_dump` and printing go through. A quantity a copy, a pickle or a dascore coordinate gives back is held unless it is the one the spelling reads as by that rule (`edge::hold_given`), so a quantity read after a change keeps its meaning through them. The table's reading keeps the units' names, not the objects pint holds for them: where pint makes a unit only on first use (a prefixed unit) or a magnitude setting changes, the two differ after the change (`docs/deviations.md`, "Units").

`concat_coords`, `get_coord(segments=...)` and a spool's merge ask, as dascore does, whether the quantities of the inputs' units fall in one set, which compares them by value: `mm*km` joins `m**2`, and `nmile` does not join `nmi`. Inputs with one spelling none holds otherwise, or one allocation, are one quantity without asking, where the core, following the registry, finds that pint hashes it, as dascore's set does; otherwise the set is made, and a hash that overflows under a changed registry raises as in dascore. The result keeps the first input's units.

dascore's model hashes the quantity of units a coordinate is given, which converts it to base units and those to root units (`_to_unit_quantity`), and raises `OverflowError` where a float overflows (`kg**-200`, `g**200`, `Qm**11`). The core bounds the decimal exponents of the powers those conversions raise scales to, from each unit's chain of references and the base units' scales, and replays the conversions past the bound (`root::hashes`). Within the bound, the answer keeps the reads a replay would, the default system's base units and their definitions, so a changed base-unit mapping is followed (§2). Where they overflow, or the core leaves them, `edge::units` hashes the quantity as dascore does, and its error is raised; a quantity with no hash, such as an array magnitude, is refused with dascore's message.

The other places that use units stay on pint for now: `edge::bound` and request values, whose input is a quantity; `typed.rs`; the readers' quantities; and the spool's `is_data_size`, `get_byte_count`, `is_percent` and report conversions. They take quantities, or return them, and come next (lane L5).

## 2. The releases and the registry it follows

The core's table is generated from pint 0.26.2, the latest release on PyPI on 2026-12-19, as dascore 1.0.0b1's `get_registry` builds the registry, and names both releases (`PINT`, `DASCORE`). The core also follows dascore's spelling rules, so it answers only while the installed pint is 0.26.2, dascore is the pinned release, and the pin is the table's dascore. This is checked once at import, after the readers' pin check (`units::check` in `dasrust-py`); a pint without a version is another release. Under any other release every call goes to dascore, silently: the readers' warning about another dascore is the only one. pint is pinned only in the `test` extra, so CI keeps comparing the core with dascore; users' pint is not pinned. When pint or the pin moves, regenerate the table under the new releases (`scripts/units_table.py`); the table guard fails until then.

dascore's registry is public and mutable, and pint's `define` neither rebuilds its caches nor marks a change. So the core also answers only while the registry is the one its table holds (`units/follow.rs` in `dasrust-py`):

- Before its first answer the core asks dascore for its registry (`get_registry`, which builds it once) and takes the digest the generator took (`fingerprint` in `scripts/units_table.py`, `REGISTRY` in the table). The digest covers each unit key and its definition's `repr`, but not the prefixed units pint makes as it parses or the two names it can make one over (§3, step 4). A unit pint made is one as `get_name` makes it: under its own name, a prefix's name then a unit's, with the prefix's converter, no aliases, and one of the unit as its reference. An alias of one holds the same definition under another key, so it is not one: `@alias kilometer = nanometers` changes the digest. It also covers each prefix, dimension and suffix, the default system's base units, and the preprocessors and the sort by their qualified names. The core also checks the settings dascore makes: the `~` format sorted by unit names and in no locale, the `mks` default system, no reducing of dimensions or converting to preferred units, plain numbers as magnitudes, names read case for case, and no context redefining units. A change made before dasrust's import shows here, and the core then leaves every answer to dascore for the session.
- On each answer the core checks the settings again, the preprocessors (the same list, holding the same functions), the sizes of the prefixes, dimensions and suffixes, and that every unit pint has added since is a prefixed unit it made as it parsed, as the digest tells one; any other unit added since, a definition or an alias, leaves every later answer to dascore. That includes a key that would change how a string the core answers reads, such as a new name that a prefix and a plural read otherwise. It then checks each entry of the registry the answer read: the unit and prefix keys its words looked up, the names of the units and prefixes reached through them, the dimensions, and the prefixed units pint makes. Each must hold the definition it held at first, and a prefixed unit must be absent or the one pint's `get_name` makes. This catches redefinitions such as `count = 2 * radian`, which change no size, and leaves to dascore only the answers that read them. An answer that read the default system's base units (a simplification, or a hash past its bound, §1) also checks that the system, its base-unit mapping, and each root unit's mapping and items are the objects found, so a session that maps `meter` to `centimeter` gets pint's answer. The check costs 0.25 to 0.6 µs an answer (§8).

Where anything differs, the core leaves the answer to dascore.

Writing to pint's or dascore's private caches directly (pint's `_cache`, such as `_cache.root_units`, and `_base_units_cache`; dascore's `lru_cache`s) is unsupported. The core never reads them and does not look for writes to them.

The core assumes the C locale for numbers, as dascore's `{:n}` exponents print there.

## 3. How pint reads a string, and what the core does

The core is a port of pint's pipeline over a declared subset, and it declines everything outside the subset.

1. **Preprocessing.** pint's registry preprocessors run first, in order: `×`→`*`, `‰`→` permille `, `%`→` percent `, then dascore's temperature rewrite. Then come pint's string rewrites: `,` deleted, ` per `→`/`, the `squared`/`cubed`/`square`/`sq` words, a number touching a name, superscript exponents → `**(n)`, `·`/`⋅`→`*`, `^`→`**`. The core applies the rewrites it can do exactly (` per `, superscripts, `·`, `^`). It declines any string with a comma, one of the power words, a number touching a name or a `.`, superscript decimals or fractions, or text the temperature rewrite could match (`°` anywhere, or `deg`/`Deg` followed by `C` or `F`). It also declines a bracketed number (`"m (1e-9)"`), which dascore warns about once per string.
2. **Tokens.** These are Python's `tokenize` tokens. The core reads names (ASCII letters, digits and `_`, plus the non-ASCII letters the registry's names use), numbers (`[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?`, no leading zero, none past float64), `* / ** - ( )` and spaces. It declines `+`, `//`, tabs and other characters, strings over 256 bytes, and a number followed by `(`. The last makes pint's two tokenizers, with and without `uncertainties`, agree on everything the core reads.
3. **Tree.** This is pint's `build_eval_tree`, priorities and quirks included. For example, a `(` after an operand multiplies without a priority check, so `m/s (Hz)` is `m/(s·Hz)` while `m/s Hz` is `(m/s)·Hz`.
4. **Names.** This is pint's `get_name`: the key, else every prefix × unit × suffix reading. The core declines a word with no reading, a word with more than one (pint logs a warning), a reading that makes a new prefixed unit under a name pint defines already, and a reading whose prefixed symbol pint would look up twice. It also leaves to pint the two units whose names are a prefix's and another unit's, `milliarcsecond` and `kilometer_per_second`, and the units defined through them: pint's parse of the prefixed word (`milliarcseconds`) writes its own prefixed unit over the definition for the rest of the session, which changes how `mas` and `kps` spell.
5. **Arithmetic.** This is Quantity arithmetic with Python's numbers, which keep pint's int and float types (`m/s` has magnitude `1.0`, `m` has `1`), and ordered unit containers that drop a term only on a product or quotient.
6. **Spelling.** This is pint's `~` format: symbols; the numerator, then each denominator term divided out, each part sorted by canonical name; exponents by `{:n}`; `""` for no units, which dascore makes `"dimensionless"`. dascore's exact form is used where `{:n}` would round an exponent: container order, `symbol ** exponent` with Python's `repr`, joined with ` * `. `num.rs` prints floats as Python does.
7. **Factors.** First the dimensionality check, which declines fractional dimension exponents rather than port `_clean_exponent`. Then pint's `_get_root_units` of `from / to`: each scale is gathered into a numerator or denominator keyed by Python equality, pint's cancelling loop runs, and the product is taken in pint's order with Python's `**`. The table keeps each definition's scale and reference as pint holds them, so a chain such as foot → yard/3 → 0.9144 m replays exactly: `ft` → `m` is `0.30479999999999996`.
8. **Simplest units.** Root units, then the default system's base units (`gram` → `kilogram`), with pint's conversion of the root factor and of the magnitude to them: the core declines where either overflows a float (`g**-1000`, `kg**-200`), where pint raises. The result is read back as dascore reads it, and the core declines where it cannot. It also declines the root units a registry built from an empty disk cache holds stale (`STALE`): pint caches strain's root units as none while dascore builds the registry, so a session that started without the disk cache simplifies `strain` to `dimensionless`, and one that started with it to `ϵ`. pint answers as the session holds them. Hashing a quantity takes the same steps, then the base units' root units, and the core bounds or replays them as it spells units (§1).

## 4. The table

`scripts/units_table.py` writes `crates/dasrust-core/src/units/table.rs` from the registry dascore builds, made without pint's disk cache. The table holds:

- each definition with its name, symbol, scale (the int or float pint computed), whether it is a base unit, whether the core reads it (multiplicative all the way down, and no `delta_` unit), and its reference;
- the sorted keys (names, symbols and aliases);
- the prefixes and their keys in pint's order, and the plural suffixes;
- the dimensions;
- the mks base units;
- the non-ASCII name letters.

It also holds the pint and dascore releases (`PINT`, `DASCORE`), the digest of the registry (`REGISTRY`, §2), the default system (`SYSTEM`), and the root units a registry built from an empty disk cache holds stale (`STALE`), found by comparing pint's cache after the build with root units computed afresh.

The generator builds the registry as dascore does, with pint's disk cache in an empty folder of its own, so the table does not depend on the machine's cache. It first checks that the registry is built as the core reads one: the preprocessors, the `~` format, the sort, case sensitivity, float numbers and the suffixes. It refuses otherwise. A prefixed unit that a parse added to the registry is left out, recognised as `get_name` makes one (§2), so an alias of one is kept. `tests/guards/test_units_table.py` fails where the table's releases are not the pins of the `test` extra, and regenerates the table in its own process and compares it with the checked-in one where pint and dascore are those releases.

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

- Conversion factors come from caches keyed by value. dascore's `_get_conversion_factors` is keyed by the two quantities, which compare by value, so an earlier conversion between quantities equal by value, in another order or of another magnitude and unit (`("m", "12 inch")` for `("m", "ft")`), answers a later one. pint's root-unit and conversion caches are keyed by unit containers, which ignore order, and the quotient `from / to` of two conversions can be one container. A conversion can therefore get the factors of an earlier one, which may differ in the last place, be scaled otherwise, or be floats where ints would come.
- Exact spellings come from caches keyed by unit, which ignore container order: dascore's `_unit_to_str` for each spelling, and pint's `_base_units_cache` for the base units a simplification spells. For units with a rounded exponent (printed in container order) the first order a session meets wins.

Where the core leaves a string to dascore, these caches answer as they do in dascore.

## 7. Tests

- `tests/core/test_units.py` compares each answer the core gives, through the engine's `units_core` hook, with dascore's first call. That call is made in two processes of their own (`tests/core/units_oracle.py`), one that built the registry with an empty pint disk cache and one that built it from the cache the first left, each restoring the registry and every cache as built before each question. The call must neither warn nor log, and factors are compared bit for bit, with ints kept apart from floats. Its cases:
  - every unit key, bare, plural and under every prefix;
  - the strings files and users give, all of which the core must answer;
  - seeded random products, quotients and powers, for all four answers;
  - every unit string dascore reads from the test data files;
  - temperatures, percent, data sizes, the empty string and dimensionless units;
  - malformed strings, which the core leaves and which raise dascore's errors;
  - bracketed factors, which warn as in dascore;
  - units a parse replaces (`mas` after `milliarcseconds`), strain's stale root units, and conversions that overflow, which the core leaves;
  - the public calls, through `both`;
  - units whose spelling reads back otherwise, through `both`, given as text, as a quantity, pickled, and from a dascore coordinate;
  - changes to dascore's registry, each in its own process: settings, preprocessors, a context, definitions and aliases before dasrust's import and after the core's first answers (an alias of a unit pint made, a base-unit mapping), compared with dascore's answers and with the core's switch;
  - units kept as made, each in its own process: through a registry change (`@alias meter = nmile`, a new `km`), converted and indexed; every quantity of the common, random and read-back strings, after a change turns the core off; through dascore's twin, copied and dumped; and through `concat_coords` and `segments`, compared by quantity;
  - units whose base units overflow a float as a coordinate is given them, made, set and converted to, and each unit of a pool to powers about the overflow; within the bound after a base-unit mapping changes; and a quantity with no hash;
  - a quantity read after a change through a copy and a pickle, and a concatenation of units one by spelling or by allocation after the default system changes;
  - the gate: on under the pins in the test process, and off under another pint, a pint with no version, or another dascore, each in its own process.
- Each test also requires a share of the cases to be answered, so a core that declined everything would fail.
- `tests/core/test_deviations.py::TestUnits` asserts the two cache deviations where the core answers, and dascore's own answers where it does not, and the table's reading kept through a prefix's redefinition and a magnitude setting, each in its own process. `tests/core/test_units.py` also runs it under another pint.
- The units tests pass with an empty `XDG_CACHE_HOME`, where pint builds the registry without its disk cache.
- `crates/dasrust-core/src/units/*` unit tests cover Python's number formats, pint's precedence, the factor chain, overflow, the stale root units, the reads an answer keeps, spellings that read back otherwise, and the hash's bound and replay.

## 8. Speed

These were measured on the shared box under the load of other agents' builds and tests: a one-minute load of 5 to 6, so without the bench's idle wait (`DASRUST_BENCH_ANYWAY=1`). `OMP_NUM_THREADS=1`; before is main at 0856024.

| call, 1,000 times | before | after |
|---|---|---|
| `set_units` with unit strings the session has not seen (a file's worth of channel units, each distinct, such as `kHz/mV`) | 158 ms | 6.9 ms |
| `set_units` with five strings dascore's caches already hold | 2.7 ms | 1.2 ms |
| `simplify_units` of coordinates in such units | 415 ms | 25.5 ms |

The ledger rows that build or read coordinates with units barely move, at the default threads and at one. These rows are `get_example_patch`, `CoordManager.update`, `Patch(data, coords={3 arrays}, dims)`, `select(time=...)` on the example patch, and the scan and read rows of DASDAE, PRODML, Febus, Terra15, OptoDAS, TDMS, SEG-Y and SAC. A reader parses each distinct string once a file, and dascore's caches already answered repeats quickly. In one paired run, dasrust's ratio to dascore stayed within 0.02 of before on every row but one. The exception is PRODML's read at one thread, 0.35x before and 0.38x after, where dascore's own time fell 12%. dasrust's absolute times stayed within 1.05x of before on every row but Febus's scan at the default threads, at 1.06x, where dascore's own time rose 4%. Rerunning the noisiest rows at a load of 10 moved them by up to 15% either way, so neither difference is a measured slowdown.

The registry check (§2) adds 0.25 to 0.6 µs to each answer: about 0.25 µs for `m`, 0.4 to 0.5 µs for `km/s`, and 0.6 µs for `kg*m/s**2`, against 0.5 to 7 µs for the answers themselves (best of five runs of 200,000 calls through the test hook, with the check and without, `OMP_NUM_THREADS=1`, at a load of about 1).

With it, the read-back of each spelling (§1) and the replayed base-unit conversions (§3, step 8), the rows above cost more than at the core's first version. Measured back to back with that version's build, best of five runs, at a load of about 2:

| call, 1,000 times | first version | now |
|---|---|---|
| `set_units` with unit strings the session has not seen (`kHz/mV`, ...) | 5.1 ms | 7.3 ms |
| `set_units` with five strings already seen | 1.15 ms | 1.9 ms |
| `simplify_units` of coordinates in such units (`kHz/mV*rad`, ...) | 23.5 ms | 32 ms |

The replays are about 2 µs of a `simplify_units`; the rest is the registry check, once for each answer a call asks for, and a second reading where a spelling does not have the given string's tokens (`kHz * rad / mV` of `kHz/mV*rad`).

Replaying the hash on every spelling cost about 2.5 µs a call (`set_units` unseen 6.6 to 9.3 ms, seen 1.9 to 3.6 ms, mostly strain's stale root units sent to dascore). The bound (§1) leaves the replay to units past it. With it, measured back to back with the previous head at a load of 3 to 4, best of five: 6.6 to 6.8 ms, 1.9 to 1.87 ms, and 29.7 to 30.2 ms for the three rows.

## 9. Left for lane L5

These differ from dascore on main already, with the core on or off:

- `get_coord(..., units="m/")` raises pint's `DefinitionSyntaxError`, where dascore's model wraps it in a `ValidationError`.
- Unit strings that pass through the spool's index or catalog, or units the engine makes from others, carry only the spelling, so `nmile` read back from them is nautical mile. After a change to dascore's registry that reads them otherwise, they read as the table does, where dascore reads them as the registry then does. The held units of §1 cover coordinates made from a units argument, a file's units, a pickle and a dascore coordinate.
