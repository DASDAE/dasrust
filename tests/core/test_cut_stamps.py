"""Cut stamps survive unions and their later views as at the pin."""

import numpy as np
import pandas as pd
import pytest

from boundary import both


def _spool(dc):
    patch = dc.Patch(
        data=np.zeros((10, 3)),
        coords={"x": np.arange(10), "y": np.arange(3)},
        dims=("x", "y"),
    )
    return dc.spool(patch)


class TestBlankStamps:
    """Unions keep blank columns for stamps stated by either operand."""

    @pytest.mark.parametrize("annotated", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_cut_of_union(self, annotated, reverse):
        """A fresh cut clears the other kind's stamps without losing columns."""

        def run(dc):
            spool = _spool(dc)
            annotations = dc.AnnotationSet(
                pd.DataFrame({"x_min": [2], "x_max": [4]}), dims=("x",)
            )
            cut = spool.cut(annotations) if annotated else spool.cut(x=[[2, 4]])
            union = spool + cut if reverse else cut + spool
            result = union.cut(x=[[2, 4]]) if annotated else union.cut(annotations)
            contents = result.get_contents()
            return contents, contents.dtypes.to_dict(), list(result)

        assert both(run).error is None
