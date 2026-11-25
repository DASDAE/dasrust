"""
Windows on the daso3 backend: an operation run in each window and blended,
`apply`, the window reductions and `rolling` give what dascore's numpy
backend gives, their data daso3 arrays.
"""

import numpy as np
import pytest

from boundary import both
from proc.signal_cases import build_signal, signal_case
from proc.test_backend_gate import on_backend


def _scaled(tiles):
    """Each window scaled to unit root mean square, as gain control does."""
    rms = np.sqrt(np.mean(np.asarray(tiles.data) ** 2)) or 1.0
    return tiles.update(data=np.asarray(tiles.data) / rms)


FORMS = {
    "detrend": lambda p: p.window(time=8, samples=True).detrend("time"),
    "taper": lambda p: p.window(time=8, samples=True).taper(time=0.1),
    "mean": lambda p: p.window(time=8, samples=True).mean(),
    "max": lambda p: p.window(time=8, step=4, samples=True).max(),
    "std": lambda p: p.window(time=8, step=4, ends="drop", samples=True).std(),
    "reduce": lambda p: p.window(time=8, samples=True).reduce(np.percentile, 80),
    "apply": lambda p: p.window(time=8, samples=True).apply(_scaled),
    "rolling": lambda p: p.rolling(time=4, samples=True).mean(),
    "rolling_step": lambda p: p.rolling(time=4, step=2, samples=True).max(),
}


class TestBackendWindows:
    """Each window form on the daso3 backend, as on dascore's numpy one."""

    @pytest.mark.parametrize("number", range(4))
    @pytest.mark.parametrize("form", FORMS)
    def test_form(self, form, number):
        """One window form on one generated patch."""
        case = signal_case(number)
        both(on_backend(FORMS[form], lambda dc: build_signal(dc, case)))
