"""Materialized union operands retain only their own rows and stated stamps."""

import pickle

import numpy as np
import pytest

from boundary import both


def _patch(dc):
    return dc.Patch(
        data=np.zeros((12, 2)),
        coords={"x": np.arange(12), "y": np.arange(2)},
        dims=("x", "y"),
        attrs={"station": "keep"},
    )


def _materialized(spool, how):
    return spool.sort("station") if how == "sort" else spool.select(x=(0, 8))


def _shown(spool):
    """Contents and exact column types survive serializing a union."""
    contents = spool.get_contents()
    restored = pickle.loads(pickle.dumps(spool)).get_contents()
    return contents, contents.dtypes.to_dict(), restored, restored.dtypes.to_dict()


class TestMaterializedStamps:
    """Sorting, trimming and restating build catalogs from presented rows."""

    @pytest.mark.parametrize("how", ["sort", "trim"])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_hidden_window_is_outside_materialized_catalog(self, how, reverse):
        """An excluded attr cannot suppress a stamp once its view is restated."""

        def run(dc):
            patch = _patch(dc)
            cut = dc.spool(patch).cut(x=[[3, 6]])
            plain = dc.spool(
                [patch, patch.update_attrs(window=9, station="discard")]
            ).select(station="keep")
            part = _materialized(plain, how)
            union = part + cut if reverse else cut + part
            return _shown(union)

        assert both(run).error is None

    @pytest.mark.parametrize("how", ["sort", "trim"])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_materialized_union_loses_presented_only_stamps(self, how, reverse):
        """A restated operand keeps its stamped names, not presentation alone."""

        def run(dc):
            patch = _patch(dc)
            plain = dc.spool(patch)
            cut = plain.cut(x=[[3, 6]])
            part = _materialized(cut + plain, how)
            union = part + cut if reverse else cut + part
            return _shown(union)

        assert both(run).error is None

    def test_snapped_union_keeps_only_stated_stamps(self):
        """A one-part restatement drops a union's presentation-only typing."""

        def run(dc):
            plain = dc.spool(_patch(dc))
            union = plain.cut(x=[[3, 6]]) + plain
            return _shown(union.snap_coords("x"))

        assert both(run).error is None
