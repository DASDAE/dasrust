"""A union decides stamp types from each operand's whole catalog."""

import numpy as np
import pytest

from boundary import both


class TestCatalogStamps:
    """An unstamped value outside a view still controls a union's dtype."""

    @pytest.mark.parametrize("view", ["slice", "select", "empty"])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_unselected_window(self, view, reverse, nested):
        """Nullable stamp typing stops at any operand catalog carrying the attr."""

        def run(dc):
            patch = dc.Patch(
                data=np.zeros((10, 3)),
                coords={"x": np.arange(10), "y": np.arange(3)},
                dims=("x", "y"),
                attrs={"station": "plain"},
            )
            cut = dc.spool(patch).cut(x=[[2, 4]])
            plain = dc.spool([patch, patch.update_attrs(window=7, station="stamped")])
            selected = {
                "slice": lambda: plain[:1],
                "select": lambda: plain.select(station="plain"),
                "empty": lambda: plain[:0],
            }[view]()
            union = selected + cut if reverse else cut + selected
            if nested:
                union = cut + union
            contents = union.get_contents()
            return contents, contents.dtypes.to_dict(), list(union)

        assert both(run).error is None

    @pytest.mark.parametrize("missing", [None, np.nan, ""])
    def test_unstated_window(self, missing):
        """Missing ordinary attrs do not suppress a cut's nullable stamp type."""

        def run(dc):
            patch = dc.Patch(
                data=np.zeros(10), coords={"x": np.arange(10)}, dims=("x",)
            )
            cut = dc.spool(patch).cut(x=[[2, 4]])
            plain = dc.spool(patch.update_attrs(window=missing))
            contents = (cut + plain).get_contents()
            return contents, contents.dtypes.to_dict()

        assert both(run).error is None

    def test_unselected_window_in_directory(self, tmp_path):
        """An index's whole attr catalog also includes its unselected patches."""

        def run(dc):
            patch = dc.Patch(
                data=np.zeros(10),
                coords={"x": np.arange(10)},
                dims=("x",),
                attrs={"station": "plain"},
            )
            folder = tmp_path / dc.__name__
            folder.mkdir(exist_ok=True)
            patch.io.write(folder / "plain.h5", "DASDAE")
            patch.update_attrs(window=7, station="stamped").io.write(
                folder / "stamped.h5", "DASDAE"
            )
            plain = dc.spool(folder).update(progress=None).select(station="plain")
            contents = (dc.spool(patch).cut(x=[[2, 4]]) + plain).get_contents()
            return contents[["window"]], contents["window"].dtype

        assert both(run).error is None
