"""
The counterpart review of R3b's fixes (`.scratch/review-r3b/codex.md`),
each a case that failed before its fix.
"""

import contextvars
import importlib
import threading
import warnings
from fractions import Fraction

import numpy as np
import pytest
from dascore.io.optodas.core import OptoDASPatchAttrs
from dascore.utils.downloader import fetch

import dasrust
from boundary import both
from test_spectral_analyses import numpys

TINY = np.nextafter(np.float32(0), np.float32(1))


TOPS = {
    "uint64": [2**64 - 3, 2**64 - 2, 2**64 - 1],
    "int64": [2**63 - 3, 2**63 - 2, 2**63 - 1],
}


@pytest.mark.parametrize("dtype", ["uint8", "uint64", "int64"])
@pytest.mark.parametrize(
    "bounds", [(None, -1), (2**64, None), (-(2**64), -1), (2**65, 2**66)]
)
def test_bounds_past_the_int64_range(dtype, bounds):
    """A bound past the int64 range is clipped to it, as dascore clips it,
    and uint64 labels past an int64 compare exactly (item 1). Descending
    labels past an int64 are left out: dascore's labels give all of them
    for a start of 2**64.
    """
    datas = [np.arange(3, dtype=dtype), np.arange(3, dtype=dtype)[::-1]]
    if dtype in TOPS:
        datas.append(np.array(TOPS[dtype], dtype=dtype))
    if dtype == "int64":
        datas.append(np.array(TOPS[dtype][::-1], dtype=dtype))
    both(lambda dc: [dc.get_coord(data=d).select(bounds)[0].values for d in datas])


def test_a_validation_waiting_on_another_scan(monkeypatch):
    """A validation waiting on a scan in another thread does not hold it
    (item 2).
    """
    path = fetch("opto_das_1.hdf5")
    dasrust.scan(path)
    original = OptoDASPatchAttrs.from_dict.__func__
    finished = []

    def validate(cls, *args, **kwargs):
        if threading.current_thread() is threading.main_thread() and not finished:
            worker = threading.Thread(
                target=lambda: finished.append(len(dasrust.scan(path)))
            )
            worker.start()
            worker.join(20)
            finished.append(not worker.is_alive())
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(OptoDASPatchAttrs, "from_dict", classmethod(validate))
    dasrust.scan(path)
    assert finished == [1, True]


@pytest.mark.parametrize(("amplitude", "step"), [(1e-20, 1e30), (1e20, 1e-30)])
def test_normalized_correlate_past_its_steps_float(amplitude, step):
    """A normalized spectrum times the step past float32 is numpy's (item 4)."""
    data = np.zeros((2, 8), dtype="f4")
    data[:, 3] = amplitude
    call = lambda p: p.correlate(distance=0, samples=True, normalize=True)  # noqa: E731
    with np.errstate(all="ignore"):
        numpys(call, data, step=step)


def test_a_windowed_subnormal_detrend():
    """A window's detrend of subnormal floats is scipy's (item 5)."""
    data = np.zeros((1, 8), dtype="f4")
    data[0, 0] = TINY
    numpys(lambda p: p.window(time=4, samples=True).detrend("time"), data)


def test_a_strided_subnormal_detrend():
    """So is one along an axis strided in memory (item 5)."""
    data = np.zeros((8, 3), dtype="f4")
    data[0, 0] = TINY
    numpys(lambda p: p.detrend("distance"), data)


def test_a_slope_filter_of_subnormal_floats():
    """Subnormal data under a large step are numpy's to filter (item 6)."""
    data = np.zeros((4, 8), dtype="f4")
    data[:, 1] = TINY
    call = lambda p: p.slope_filter(filt=[1, 2, 3, 4], invert=True)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            numpys(call, data, step=1e30)


@pytest.mark.parametrize("first", [2**64, -(2**64)])
def test_ids_of_a_pair_past_the_ints(first):
    """A tuple step past numpy's ints has no id, as an object array has
    none (item 7).
    """
    both(lambda dc: dc.get_coord(shape=(3,), step=(first, 1)).data_id)


def test_a_small_exact_float_step():
    """A float step of 2**-121 is the fraction 1/2**121 (item 8)."""

    def coord(dc):
        part = dc.get_coord(start=0.0, step=2.0**-121, shape=(3,))
        return dc.get_coord(segments=[part], step=Fraction(1, 2**121))

    both(coord)


def test_a_shared_wrapping_block_in_three_threads():
    """A shared block closing in one thread leaves another's open (item 10)."""
    shared, off = dasrust.integer_wrapping(True), dasrust.integer_wrapping(False)
    steps = [threading.Event() for _ in range(4)]
    seen = []
    before = dasrust.set_integer_wrapping(False)

    def a():
        with shared:
            steps[0].set()
            steps[2].wait(5)
        steps[3].set()

    def c():
        steps[0].wait(5)
        with off:
            steps[1].set()
            steps[3].wait(5)
            steps[3].wait(1)

    def b():
        steps[1].wait(5)
        with shared:
            steps[2].set()
            steps[3].wait(5)
            seen.append(dasrust.set_integer_wrapping(False))
            dasrust.set_integer_wrapping(True)

    threads = [threading.Thread(target=f) for f in (a, c, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    dasrust.set_integer_wrapping(before)
    assert seen == [True]


def test_native_readers_in_two_contexts():
    """Blocks of two contexts on one thread close their own (item 11)."""
    cm = dasrust.native_readers(False)
    a, b = contextvars.Context(), contextvars.Context()
    a.run(cm.__enter__)
    b.run(cm.__enter__)
    a.run(cm.__exit__, None, None, None)
    b.run(cm.__exit__, None, None, None)


@pytest.mark.parametrize(
    "text",
    [["1", "2"], [" 1", "2"], ["1_0", "2"], ["nan", "inf"], ["1", "r"], ["0x1", "2"]],
)
def test_numeric_text_among_numbers(text):
    """Text that parses as floats is TypeError, other text ValueError, as
    dascore's frame casts it (item 12).
    """

    def chunk(dc):
        made = [
            dc.Patch(data=np.arange(2), coords={"x": labels}, dims=("x",))
            for labels in (text, [5.0, 6.0])
        ]
        return dc.spool(made).chunk(x=None)

    both(chunk)


def test_setting_wrapping_inside_a_block():
    """The setter takes effect at once inside a block and says the setting
    before (item 13).
    """
    before = dasrust.set_integer_wrapping(False)
    try:
        with dasrust.integer_wrapping():
            assert dasrust.set_integer_wrapping(False) is True
            coord = dasrust.get_coord(data=np.array([1, 5, 120], dtype=np.int8))
            with pytest.raises(OverflowError):
                coord.update(min=np.int8(100))
        assert dasrust.set_integer_wrapping(False) is False
    finally:
        dasrust.set_integer_wrapping(before)


def test_a_module_filter_on_a_held_warning(tmp_path, monkeypatch):
    """A filter naming the module a held warning came from judges it there,
    under a stricter one for the rest (item 3; given at dascore's own site
    since main's 6af6912).
    """
    (tmp_path / "vendor_checks.py").write_text(
        "import warnings\n\n\ndef check():\n"
        "    warnings.warn('vendor validation warning', UserWarning)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    vendor_checks = importlib.import_module("vendor_checks")
    original = OptoDASPatchAttrs.from_dict.__func__

    def warned(cls, *args, **kwargs):
        vendor_checks.check()
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(OptoDASPatchAttrs, "from_dict", classmethod(warned))
    path = fetch("opto_das_1.hdf5")

    def read(dc):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("always", module="vendor_checks")
            return dc.read(path)

    both(read)
