"""Coordinates whose labels differ have other ids (DASDAE/dascore#2080)."""

import itertools

import numpy as np
import pytest

import dasrust
from boundary import both


@pytest.mark.parametrize("window", [slice(None), slice(3, 900, 7), slice(5, 6)])
def test_terms_of_every_type(window):
    """Each type of start and step gives dascore's id, and one set of labels."""

    def ids(dc):
        kinds = (float, np.float64, np.float32, int, np.int32)
        out, held = [], {}
        terms = itertools.product((0, 0.3, 1e6, 1e9), (0.1, 0.25, -1 / 3, 2))
        for start, step in terms:
            start, step = float(np.float32(start)), float(np.float32(step))
            for first, second in itertools.product(kinds, kinds):
                if first(start) != start or second(step) != step:
                    continue
                coord = dc.get_coord(start=first(start), step=second(step), shape=1_000)
                coord = coord[window]
                known = held.setdefault(coord.data_id, coord.values)
                assert np.array_equal(known, coord.values)
                out.append(coord.data_id)
        return out

    both(ids)


@pytest.mark.parametrize("last", [np.inf, np.nan, 3e38, 1e300, 5e-324, 12345678.9])
def test_the_text_of_the_last_label(last):
    """A last label is written as numpy writes it, whatever its size."""

    def data_id(dc):
        start = np.float64(last)
        return dc.get_coord(start=start, step=np.float32(0.1), shape=500).data_id

    with np.errstate(all="ignore"):
        both(data_id)


def test_equal_steps_of_other_types_in_a_spool():
    """A range on a label keeps the patches that hold it."""
    step = np.float32(0.1)
    patches = [
        dasrust.Patch(
            np.arange(1_000),
            {"x": dasrust.get_coord(start=np.float64(0), step=s, shape=1_000)},
            ("x",),
        )
        for s in (step, np.float64(step))
    ]
    for patch in patches:
        label = patch.get_array("x")[900]
        kept = [x.select(x=(label, label)).data.tolist() for x in patches]
        spool = dasrust.spool(patches).select(x=(label, label))
        assert [x.data.tolist() for x in spool] == [x for x in kept if x]
