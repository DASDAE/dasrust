# Deviations from dascore

Each deliberate difference between daso3 and dascore at the pinned commit (ac3c49f4, the `daso3-hooks` branch on dev aa861252), with the test that pins it.

## Coordinates

### `empty()` of a 0-d coordinate is a blank

dascore builds `get_coord(data=np.empty((), dtype))`, which keeps the 0-d array's uninitialized value as one stored label, so its labels and id change from call to call. daso3 returns a 0-d blank of the dtype, with no units, as `empty()` gives for every other shape.

Test: `tests/core/test_deviations.py::TestEmpty::test_scalar_coord_empties_to_a_blank`.

## Coordinate managers

### A blank's `Fraction` step survives the manager

A manager reads each coordinate it is given again, and dascore does so for a blank through `model_dump`, which writes a `Fraction` step as text: `get_coord(step=Fraction(1, 1024), shape=(101,))` comes out of `get_coord_manager` with the step `'1/1024'`, a string, and an id hashed from it. daso3 keeps the `Fraction`.

Test: `tests/core/test_deviations.py::TestManager::test_blank_keeps_its_fraction_step`.

### An unknown private name says so

`cm._x` for a name the manager does not hold raises `AttributeError` with "dascore private `_x` is not provided by daso3" where dascore's names the coordinates it holds, so a dascore path reaching a private name daso3 lacks says which. A private coordinate the manager holds is returned, as in dascore.

Test: `tests/core/test_deviations.py::TestManager::test_unknown_private_says_so`.

## Errors and warnings

### Incidental exceptions match by class of failure

Where dascore fails through Python or numpy rather than on purpose, daso3 fails the same way but not in the same words. An `AssertionError`, `TypeError`, `OverflowError`, `ZeroDivisionError` or `MemoryError` (numpy's ufunc refusals are `TypeError`s, its refused allocations `MemoryError`s) is raised as that builtin class with daso3's own message. numpy's `RuntimeWarning`s (overflow in scalar arithmetic, all-NaN slices) are not issued. A pydantic `ValidationError` holds dascore's error under dascore's title but shows none of the constructor's input. The boundary comparator counts these differences in its ledger instead of failing on them; dascore's own exceptions and warnings still match exactly.

Test: `tests/core/test_deviations.py::TestIncidental`.
