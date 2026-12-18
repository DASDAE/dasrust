"""Findings of the T1 refactor's review, kept as regressions."""

import numpy as np
import pytest
from dascore.exceptions import CoordError

import dasrust


class TestReviewT1:
    """The refactored bindings convert as they did."""

    def test_get_coord_reads_keywords_in_declared_order(self):
        """A call converts its arguments in get_coord's order, not the caller's."""
        messages = []
        for keys in (("segments", "shape"), ("shape", "segments")):
            shared = iter([3])
            with pytest.raises(CoordError) as found:
                dasrust.get_coord(**dict.fromkeys(keys, shared))
            messages.append(str(found.value))
        assert messages[0] == messages[1]

    def test_refused_text_keeps_its_message(self):
        """Text that cannot be read keeps its own message, surrogates and all."""

        class BadText(str):
            def __str__(self):
                raise ValueError("\ud800")

        data = np.empty(1, dtype=object)
        data[0] = BadText("x")
        with pytest.raises(CoordError) as found:
            dasrust.get_coord(data=data)
        assert found.value.args[0] == "\ud800"
