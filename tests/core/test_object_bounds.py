"""Object labels state usable bounds without changing their stored values."""

import numpy as np
import pytest

from boundary import both


class TestObjectBounds:
    """Summaries, patches and run records handle missing and unordered labels."""

    LABELS = (
        ["west", None, "east", float("nan")],
        [None, float("nan"), None],
        [4, None, -2, float("nan")],
        [4, "east", None],
    )

    @pytest.mark.parametrize("labels", LABELS)
    def test_summary(self, labels):
        """A summary states comparable bounds, or null when labels cannot order."""
        out = both(
            lambda dc: dc.get_coord(data=np.array(labels, dtype=object)).to_summary()
        )
        assert out.error is None

    @pytest.mark.parametrize("labels", LABELS)
    def test_auxiliary_labels_build_and_list(self, labels):
        """A patch can carry the labels, select them and expose its envelope."""

        def listed(dc):
            patch = dc.Patch(
                data=np.zeros(len(labels)),
                coords={
                    "sample": np.arange(len(labels)),
                    "label": ("sample", np.array(labels, dtype=object)),
                },
                dims=("sample",),
            )
            selected = patch.select(sample=(0, 1))
            return (
                patch.get_coord("label").to_summary(),
                selected.coords.get_array("label"),
                dc.spool(patch).get_contents(),
                "label" in str(patch),
            )

        assert both(listed).error is None

    @pytest.mark.parametrize("limit", [1, 3])
    def test_each_run_has_its_own_bounds(self, limit):
        """Missing and unordered runs do not hide another run's stated bounds."""

        def summarized(dc):
            runs = tuple(
                np.array(labels, dtype=object)
                for labels in ([None, "west", "east"], [4, "north"], [None, np.nan])
            )
            coord = dc.get_coord(runs=runs)
            with dc.config_context(max_index_runs=limit):
                return coord.to_summary(), coord[1:6].to_summary()

        assert both(summarized).error is None

    @pytest.mark.parametrize("indexer", [slice(1, 4), [0, 2], [3, 1]])
    def test_selected_objects_stay_labels(self, indexer):
        """Numbers stored as objects keep their types and do not become a grid."""

        def selected(dc):
            coord = dc.get_coord(data=np.array([1, "east", 3.5, None], dtype=object))
            taken = coord[indexer]
            return taken.values, taken.evenly_sampled, taken.to_summary()

        assert both(selected).error is None
