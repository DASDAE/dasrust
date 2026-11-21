# Deviations from dascore

Each deliberate difference between daso3 and dascore at the pinned commit (aa861252), with the test that pins it.

## Coordinates

### `empty()` of a 0-d coordinate is a blank

dascore builds `get_coord(data=np.empty((), dtype))`, which keeps the 0-d array's uninitialized value as one stored label, so its labels and id change from call to call. daso3 returns a 0-d blank of the dtype, with no units, as `empty()` gives for every other shape.

Test: `tests/core/test_deviations.py::TestEmpty::test_scalar_coord_empties_to_a_blank`.

## Errors and warnings

### Incidental exceptions match by class of failure

Where dascore fails through Python or numpy rather than on purpose, daso3 fails the same way but not in the same words. An `AssertionError`, `TypeError`, `OverflowError` or `ZeroDivisionError` (numpy's ufunc refusals are `TypeError`s) is raised as that builtin class with daso3's own message. numpy's `RuntimeWarning`s (overflow in scalar arithmetic, all-NaN slices) are not issued. A pydantic `ValidationError` holds dascore's error but shows none of the constructor's input. The boundary comparator counts these differences in its ledger instead of failing on them; dascore's own exceptions and warnings still match exactly.

Test: `tests/core/test_deviations.py::TestIncidental`.
