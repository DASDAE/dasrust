"""
Durations beside labels that are dates or numbers, as in dascore
(DASDAE/dascore#2076, #2081).
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from dascore.exceptions import ParameterError

from boundary import both

DATE = np.datetime64("2024-01-01", "ns")
SECONDS = np.arange(10) * np.timedelta64(1, "s").astype("m8[ns]")
LABELS = {
    "dates": DATE + SECONDS,
    "uneven dates": (DATE + SECONDS)[[0, 1, 5, 7]],
    "durations": SECONDS,
    "integers": np.arange(10),
    "floats": np.arange(10.0),
}
# Two and five seconds, as each library spells them.
SPELT = {
    "numpy": (np.timedelta64(2, "s"), np.timedelta64(5, "s")),
    "pandas": (pd.Timedelta("2s"), pd.Timedelta("5s")),
    "python": (timedelta(seconds=2), timedelta(seconds=5)),
    "one end": (None, np.timedelta64(5, "s")),
    "beside a date": (DATE, np.timedelta64(5, "s")),
    "null": (np.timedelta64("NaT", "ns"), None),
}


def _patch(dc, kind, **attrs):
    labels = LABELS[kind]
    data = np.arange(len(labels))
    return dc.Patch(data, {"time": labels}, ("time",), attrs=attrs)


def _labels(spool):
    return [p.get_array("time").tolist() for p in spool]


class TestSelect:
    """A range of durations takes labels that are durations, or relative=True."""

    @pytest.mark.parametrize("spelt", SPELT)
    @pytest.mark.parametrize("kind", LABELS)
    def test_patch(self, kind, spelt):
        """A coordinate and a patch say what is wrong."""
        ends = SPELT[spelt]
        refused = kind != "durations" and spelt != "null"
        for call in (
            lambda dc: dc.get_coord(data=LABELS[kind]).select(ends)[0].values,
            lambda dc: _patch(dc, kind).select(time=ends).data,
        ):
            error = both(call).error
            if refused:
                assert isinstance(error, ParameterError)
                said = "relative=True" if "dates" in kind else "numbers"
                assert "is a duration" in str(error) and said in str(error)
            elif spelt != "beside a date":
                assert error is None

    @pytest.mark.parametrize("kind", ["dates", "uneven dates"])
    def test_relative(self, kind):
        """What the message says to do."""
        for ends in (SPELT["numpy"], SPELT["python"]):
            out = both(
                lambda dc, x=ends: _patch(dc, kind).select(time=x, relative=True)
            )
            assert out.error is None and len(out.value.data)

    @pytest.mark.parametrize("spelt", SPELT)
    @pytest.mark.parametrize("kind", LABELS)
    def test_offsets(self, kind, spelt):
        """A duration is no offset along numbers either, nor a date along any."""
        for call in (
            lambda dc: _patch(dc, kind).select(time=SPELT[spelt], relative=True).data,
            lambda dc: _labels(
                dc.spool([_patch(dc, kind)]).select(time=SPELT[spelt], relative=True)
            ),
        ):
            error = both(call).error
            if kind in {"integers", "floats"} and spelt != "null":
                assert "are numbers" in str(error)

    @pytest.mark.parametrize("relative", [False, True])
    def test_dates_along_durations(self, relative):
        """The error says what they are."""
        for date in (DATE, pd.Timestamp(DATE), DATE.astype("M8[D]").item()):
            error = both(
                lambda dc, date=date: _patch(dc, "durations").select(
                    time=(None, date), relative=relative
                )
            ).error
            assert "is a date, but the labels are durations" in str(error)

    @pytest.mark.parametrize("spelt", ["numpy", "pandas", "python", "one end"])
    @pytest.mark.parametrize("kind", LABELS)
    def test_spool(self, kind, spelt):
        """At the call, before a patch is read."""

        def selected(dc):
            return dc.spool([_patch(dc, kind)] * 2).select(time=SPELT[spelt])

        error = both(lambda dc: _labels(selected(dc))).error
        assert (error is None) == (kind == "durations")
        assert (both(lambda dc: bool(selected(dc))).error is None) == (error is None)

    @pytest.mark.parametrize("other", ["dates", "integers"])
    def test_spool_of_two_kinds(self, other):
        """The durations are selected, and one after them finds none of the others."""

        def held(dc):
            return dc.spool([_patch(dc, other, tag="a"), _patch(dc, "durations")])

        for ends in (SPELT["numpy"], SPELT["pandas"], SPELT["python"]):
            out = both(lambda dc, x=ends: _labels(held(dc).select(time=x)))
            assert out.error is None and len(out.value) == 1
            out = both(lambda dc, x=ends: _labels(held(dc)[:1].select(time=x)))
            assert out.error is None and out.value == []

    def test_offsets_in_a_spool_of_three_kinds(self):
        """They select from dates and durations, and leave out numbers."""

        def held(dc):
            kinds = ("durations", "dates", "integers", "floats")
            return dc.spool([_patch(dc, kind, tag=kind) for kind in kinds])

        second = SECONDS[1]
        for ends in ((0 * second, 5 * second), (2 * second, -2 * second)):
            for plan in (lambda s: s, lambda s: s.chunk(time=None)):
                out = both(
                    lambda dc, x=ends, plan=plan: _labels(
                        plan(held(dc).select(time=x, relative=True))
                    )
                )
                assert out.error is None and len(out.value) == 2

    def test_no_durations_left(self):
        """Dates select nothing from a spool that a range left only durations."""
        for date in (DATE, pd.Timestamp(DATE)):

            def left(dc, date=date):
                made = dc.spool([_patch(dc, "dates"), _patch(dc, "durations")])
                return _labels(
                    made.select(time=SPELT["numpy"]).select(time=(date, None))
                )

            out = both(left)
            assert out.error is None and out.value == []


class TestChunk:
    """A length in time takes labels that are times."""

    @pytest.mark.parametrize("length", [np.timedelta64(3, "s"), timedelta(seconds=3)])
    @pytest.mark.parametrize("overlap", [None, 1, timedelta(seconds=1)])
    @pytest.mark.parametrize("kind", ["dates", "durations"])
    def test_times(self, kind, length, overlap):
        """Python's durations are lengths as numpy's are."""

        def chunked(dc):
            return _labels(
                dc.spool([_patch(dc, kind)]).chunk(time=length, overlap=overlap)
            )

        out = both(chunked)
        assert out.error is None and len(out.value) > 2

    @pytest.mark.parametrize("length", [np.timedelta64(3, "s"), timedelta(seconds=3)])
    @pytest.mark.parametrize("kind", ["integers", "floats"])
    def test_numbers(self, kind, length):
        """As the length or as the overlap."""
        for given in ({"time": length}, {"time": 5, "overlap": length}):
            out = both(lambda dc, x=given: dc.spool([_patch(dc, kind)]).chunk(**x))
            assert isinstance(out.error, ParameterError)
            assert "duration" in str(out.error)

    @pytest.mark.parametrize("given", [timedelta(0), -timedelta(seconds=1)])
    def test_no_length(self, given):
        """One of nothing, or below."""
        out = both(lambda dc: dc.spool([_patch(dc, "dates")]).chunk(time=given))
        assert isinstance(out.error, ParameterError)
        assert "greater than 0" in str(out.error)
