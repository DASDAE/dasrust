"""
A stream gives back what is pushed into it: the patches `chunk` makes of the
packets, as spools, windows and files, whatever thread they come from.
"""

import gc
import io
import os
import re
import signal
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import dascore
import numpy as np
import pytest
from dascore.exceptions import CoordMergeError, ParameterError

import dasrust as dc

START = np.datetime64("2024-01-01T00:00:00", "ns")


def packet(start, station="A", count=10, unit="ns", **attrs):
    """`count` samples of 10 Hz from `start` seconds, each a number of its own."""
    first = START.astype(f"M8[{unit}]") + np.timedelta64(int(start * 1000), "ms")
    coord = dc.get_coord(start=first, step=np.timedelta64(100, "ms"), shape=count)
    data = np.arange(count) + start * 10.0
    attrs = {"station": station, "data_units": "m/s", **attrs}
    return dc.Patch(data=data, coords={"time": coord}, dims=("time",), attrs=attrs)


def packets(seconds, **kwargs):
    """A packet for each of these seconds."""
    return [packet(second, **kwargs) for second in seconds]


def message(patch):
    """The patch as bytes in DASCore's Arrow format."""
    out = io.BytesIO()
    dc.write(patch, out, "DASARROW", stream=True)
    return out.getvalue()


def spans(spool):
    """The first and last sample of each patch, in seconds after `START`."""
    times = [patch.get_coord("time") for patch in spool]
    ends = [(c.min() - START, c.max() - START) for c in times]
    return [tuple(float(x / np.timedelta64(1, "s")) for x in pair) for pair in ends]


def pushed(seconds, keep=100, **kwargs):
    """A stream with a packet for each of these seconds."""
    stream = dc.stream(keep=keep)
    for item in packets(seconds, **kwargs):
        stream.push(item)
    return stream


def let_go(arrays):
    """Whether none is held any more, soon after: a thread may be the last to."""
    for _ in range(100):
        gc.collect()
        if all(array() is None for array in arrays):
            return True
        time.sleep(0.1)
    return False


def assert_equal(made, expected):
    """Patches are the same but for their ids and history."""
    made, expected = list(made), list(expected)
    assert len(made) == len(expected) > 0
    drop = {"data_id": "", "origin_id": "", "history": ()}
    for one, other in zip(made, expected, strict=True):
        assert one.dims == other.dims
        assert one.coords == other.coords
        assert one.dtype == other.dtype
        assert np.array_equal(one.data, other.data)
        assert one.attrs.update(**drop) == other.attrs.update(**drop)


class TestDocs:
    """`docs/streaming.md` says what is so."""

    def test_example_runs(self, capsys):
        """The first example runs as it stands."""
        text = (Path(__file__).parents[1] / "docs" / "streaming.md").read_text()
        example = re.search(r"```python\n(.*?)```", text, re.DOTALL)
        exec(example[1], {})
        lines = capsys.readouterr().out.splitlines()
        assert [line.split()[0][-12:-10] for line in lines] == [
            f"{second:02d}" for second in range(7)
        ]


class TestPackets:
    """What is pushed comes out."""

    @pytest.mark.parametrize("of", [lambda p: p, message, dascore.Patch])
    def test_a_cable_comes_back(self, of):
        """Patches of either library and messages come back joined, as pushed."""
        patch = dc.get_example_patch().update_attrs(data_units="1/s", gauge=np.int64(3))
        parts = dc.spool(patch).chunk(time=0.5)
        with dc.stream(map(of, parts), keep=60) as stream:
            windows = [patch for spool in stream.windows(2, 1) for patch in spool]
        assert_equal(windows, dc.spool(patch).chunk(time=2, overlap=1))
        assert_equal(stream.spool(), [patch])
        assert type(stream.spool()) is type(dc.spool(patch))

    def test_text_coordinates_part_channels(self):
        """Traces of a miniSEED file stay apart by their codes."""
        traces = dc.read(dascore.utils.downloader.fetch("etna_9n_3chan_10s.mseed"))
        parts = dc.spool(traces).chunk(time=1, keep_partial=True)
        with dc.stream(parts, keep=60) as stream:
            assert sum(1 for _ in stream.windows(2)) > 1
        expected = dc.spool(parts).chunk(time=None)
        code = lambda patch: str(patch.coords.get_array("seed_id")[0])  # noqa: E731
        assert_equal(stream.spool(), sorted(expected, key=code))

    @pytest.mark.parametrize("unit", ["ns", "us", "ms"])
    def test_dates_of_any_unit(self, unit):
        """Dates keep the unit they came in."""
        stream = pushed(range(10), unit=unit)
        expected = dc.spool(packets(range(10), unit=unit)).chunk(time=None)
        assert_equal(stream.spool(), expected)
        assert stream.spool()[0].get_coord("time").dtype == f"M8[{unit}]"

    @pytest.mark.parametrize("off, stretches", [(0.015, 1), (0.025, 2)])
    def test_a_clock_that_jumps(self, off, stretches):
        """A packet more than a fifth of a step early or late begins a stretch."""
        for start in (1 - off, 1 + off):
            assert len(pushed([0, start]).spool()) == stretches

    def test_quantities_are_text(self):
        """An attr's quantity comes out as the Arrow format's reader gives it."""
        gauge = dc.get_quantity("10 m")
        stream = pushed([0], gauge=gauge)
        stream.push(message(packet(1, gauge=gauge)))
        assert stream.spool()[0].attrs.gauge == "10 m"

    def test_varying_attrs_are_refused(self):
        """An attr that differs from packet to packet is an error, as in `chunk`."""
        stream = dc.stream(keep=100)
        for second in range(70):
            stream.push(packet(second, count_of=second))
        with pytest.raises(CoordMergeError, match="count_of"):
            stream.spool()
        with pytest.raises(CoordMergeError, match="count_of"):
            next(stream.windows(5))

    def test_left_out(self):
        """An old packet and one of the future are left out with a warning."""
        stream = pushed([200])
        year = np.timedelta64(365 * 10, "D")
        for late in (packet(99), packet(200).update_coords(time_min=START + year)):
            with pytest.warns(UserWarning, match="left out"):
                stream.push(late)
        assert spans(stream.spool()) == [(200, 200.9)]

    def test_empty(self):
        """A stream given nothing holds an empty spool and ends at once."""
        with dc.stream([], keep=60) as stream:
            assert list(stream.windows(5)) == []
        assert len(stream.spool()) == 0


class TestRefused:
    """A call written wrongly says what to write."""

    def test_source_that_is_no_iterable(self):
        """A function is shown its iterator."""
        with pytest.raises(TypeError, match=r"iter\(function, None\)"):
            dc.stream(io.BytesIO().read, keep=60)

    def test_keep_too_short(self):
        """Windows that do not fit are told the `keep` they need."""
        with pytest.raises(ParameterError, match="at least 14420 s"):
            dc.stream(keep=3600).windows(7200)

    @pytest.mark.parametrize("packet", [b"000001D ", bytearray(b""), 5, None, "x"])
    def test_what_is_no_patch(self, packet):
        """Anything but a patch or one's bytes is shown how to decode it."""
        shown = r"map\(decode, messages\)"
        with pytest.raises((ParameterError, TypeError), match=shown):
            dc.stream(keep=60).push(packet)

    @pytest.mark.parametrize("keep", [0, -1, None, dc.get_quantity("5 m"), "x"])
    def test_lengths_of_no_time(self, keep):
        """A length is one of time."""
        with pytest.raises(ValueError):
            dc.stream(keep=keep)

    def test_times_not_dates(self):
        """A packet's times are evenly spaced dates."""
        patch = dc.get_example_patch()
        for bad in (patch.mean("time"), patch.rename_coords(time="t")):
            with pytest.raises(ParameterError, match="evenly spaced dates"):
                dc.stream(keep=60).push(bad)


class TestWindows:
    """Windows pass while data come."""

    def test_waits_for_data(self):
        """A loop that waits is given a window as soon as it is due."""
        stream = pushed(range(5))
        windows = stream.windows(np.timedelta64(5, "s"), wait=dc.get_quantity("1 s"))
        timer = threading.Timer(0.2, lambda: [stream.push(p) for p in packets([5, 6])])
        timer.start()
        assert spans(next(windows)) == [(0, 4.9)]

    def test_lost_windows_are_counted(self):
        """A slow loop is told how many windows it missed, once."""
        stream = pushed(range(5), keep=20)
        windows = stream.windows(5, wait=0)
        stream.push(packet(5))
        assert spans(next(windows)) == [(0, 4.9)]
        for item in packets(range(6, 60)):
            stream.push(item)
        with pytest.warns(UserWarning, match="7 windows were passed over") as caught:
            assert spans(next(windows)) == [(40, 44.9)]
            assert spans(next(windows)) == [(45, 49.9)]
        assert len(caught) == 1

    def test_an_uneven_clock(self):
        """A packet a microsecond early loses and repeats no sample."""
        early = START + np.timedelta64(999_999, "us")
        parts = [packet(0), packet(1).update_coords(time_min=early), packet(2)]
        stream = dc.stream(keep=60)
        for part in parts:
            stream.push(part)
            assert stream.spool()[0].data[-1] == part.data[-1]
        stream.close()
        samples = [patch.data for window in stream.windows(1) for patch in window]
        assert np.array_equal(np.concatenate(samples), np.arange(30))

    @pytest.mark.parametrize("unit", ["ns", "s"])
    def test_a_slow_clock(self, unit):
        """A sample at a window's end is in the next one alone."""
        start, step = START.astype(f"M8[{unit}]"), np.timedelta64(30, "s")
        coord = dc.get_coord(start=start, step=step, shape=20)
        stream = dc.stream(keep=1000)
        stream.push(dc.Patch(np.arange(20), {"time": coord}, ("time",)))
        stream.close()
        assert [len(w[0].data) for w in stream.windows(300, wait=0)] == [10, 10]

    def test_interrupt(self):
        """Ctrl-C ends a loop that waits."""
        # a process started in the background ignores it, unless told
        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        main = threading.main_thread().ident
        threading.Timer(0.3, signal.pthread_kill, (main, signal.SIGINT)).start()
        try:
            with pytest.raises(KeyboardInterrupt):
                next(dc.stream(keep=60).windows(5))
        finally:
            signal.signal(signal.SIGINT, before)


class TestEnd:
    """A stream ends once, for all who use it."""

    def test_a_source_that_fails(self):
        """Its error is raised after the windows left, by `push` and by `close`."""

        def source():
            yield from packets(range(12))
            raise ConnectionError("the cable is cut")

        stream, seen = dc.stream(source(), keep=60), []
        with pytest.raises(ConnectionError, match="cable is cut"):
            for window in stream.windows(5):
                seen += spans(window)
        assert seen == [(0, 4.9), (5, 9.9)]
        for call in (lambda: stream.push(packet(12)), stream.close):
            with pytest.raises(ConnectionError, match="cable is cut"):
                call()
        assert spans(stream.spool()) == [(0, 11.9)]

    def test_a_caught_error_holds_no_data(self):
        """Once a source's error has closed a stream, its data are let go."""
        arrays = []

        def source():
            for item in packets(range(10)):
                arrays.append(weakref.ref(item.data))
                yield item
            raise ConnectionError("the cable is cut")

        def run():
            with dc.stream(source(), keep=60) as stream:
                list(stream.windows(5))

        with pytest.raises(ConnectionError):
            run()
        assert len(arrays) == 10 and let_go(arrays)

    def test_an_error_no_one_asks_for_holds_no_data(self):
        """Nor does the stream that it ended, where `map` called what failed."""
        arrays, failed = [], threading.Event()

        def decode(second):
            if second == 10:
                failed.set()
                raise ConnectionError("the cable is cut")
            item = packet(second)
            arrays.append(weakref.ref(item.data))
            return item

        stream = dc.stream(map(decode, range(11)), keep=60)
        assert failed.wait(10)
        del stream
        assert len(arrays) == 10 and let_go(arrays)

    def test_a_source_is_opened_once(self):
        """One that connects in `__iter__`, say."""
        opened = []

        class Source:
            def __iter__(self):
                opened.append(self)
                return self

            def __next__(self):
                raise StopIteration

        with dc.stream(Source(), keep=60) as stream:
            assert not list(stream.windows(1))
        assert len(opened) == 1

    def test_a_source_that_ends_last_holds_no_data(self):
        """The thread that reads a source lets go of a closed stream's data."""
        arrays, read, end = [], threading.Event(), threading.Event()

        def source():
            for item in packets(range(10)):
                arrays.append(weakref.ref(item.data))
                yield item
            del item
            read.set()
            end.wait(10)

        stream = dc.stream(source(), keep=60)
        assert read.wait(10)
        stream.close()
        del stream
        end.set()
        assert len(arrays) == 10 and let_go(arrays)

    def test_close_does_not_wait_for_a_source(self):
        """A source that never gives a thing keeps no one waiting."""
        asked, never = threading.Event(), threading.Event()

        def source():
            asked.set()
            never.wait(10)
            yield from ()

        with dc.stream(source(), keep=60) as stream:
            assert asked.wait(10)
            start = time.monotonic()
        assert time.monotonic() - start < 5
        with pytest.raises(ParameterError, match="closed"):
            stream.push(packet(0))
        never.set()

    def test_an_error_under_way_is_the_one_raised(self):
        """The end of a `with` block hides no error of the block's."""
        with pytest.raises(ZeroDivisionError):
            with dc.stream([5], keep=60) as stream:
                with pytest.raises(TypeError):
                    list(stream.windows(5))
                1 / 0

    @pytest.mark.parametrize("closed", [True, False])
    def test_a_program_ends_while_its_source_waits(self, closed):
        """Also where the source wakes as the interpreter ends."""
        code = f"""
import time
import dasrust as dc
def source():
    while True:
        time.sleep(0.001)
        yield dc.get_example_patch()
stream = dc.stream(source(), keep=60)
while not len(stream.spool()):
    time.sleep(0.01)
if {closed}:
    stream.close()
"""
        programs = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(3)]
        assert [program.wait(60) for program in programs] == [0, 0, 0]

    def test_a_program_ends_with_packets_not_saved(self, tmp_path):
        """What had come is written as it ends."""
        code = f"""
import time
import dasrust as dc
def source():
    yield dc.get_example_patch()
    time.sleep(60)
stream = dc.stream(source(), keep=600)
stream.save({str(tmp_path)!r}, time=60)
while not len(stream.spool()):
    time.sleep(0.01)
"""
        assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0
        (saved,) = dc.spool(tmp_path).update()
        np.testing.assert_array_equal(saved.data, dc.get_example_patch().data)


class TestSave:
    """A folder holds what came in."""

    def test_folder_holds_all(self, tmp_path):
        """Late packets too, whatever was there before `save`, once each."""
        stream = pushed(range(3))
        with stream:
            stream.save(tmp_path / "new", time=10)
            order = [*range(3, 7), *range(8, 15), 7, *range(15, 25)]
            for second in order:
                stream.push(packet(second))
                stream.push(packet(second, station="B"))
        spool = dc.spool(tmp_path / "new")
        assert len(list((tmp_path / "new").glob("*.h5"))) == 3
        whole = {p.attrs.station: p for p in spool.chunk(time=None)}
        assert spans([whole["A"], whole["B"]]) == [(0, 24.9), (3, 24.9)]
        assert np.array_equal(whole["A"].data, np.arange(250.0))

    def test_dates_in_minutes(self, tmp_path):
        """A file's name has its start to the second, whatever its dates' unit."""
        start, step = START.astype("M8[m]"), np.timedelta64(1, "m")
        coord = dc.get_coord(start=start, step=step, shape=20)
        with dc.stream(keep=3600) as stream:
            stream.save(tmp_path)
            stream.push(dc.Patch(np.arange(20), {"time": coord}, ("time",)))
        (name,) = os.listdir(tmp_path)
        assert name.startswith("2024-01-01T00-00-00_")

    def test_a_folder_that_cannot_be_made(self, tmp_path):
        """Is named."""
        (tmp_path / "file").touch()
        with dc.stream(keep=200) as stream, pytest.raises(OSError, match="file"):
            stream.save(tmp_path / "file" / "folder")

    def test_a_folder_that_fails_ends_the_stream(self, tmp_path):
        """An error of the writer's is raised by the loop and by `close`."""
        stream = pushed(range(3))
        stream.save(tmp_path / "gone", time=5)
        (tmp_path / "gone").rmdir()
        (tmp_path / "gone").touch()
        stream.push(packet(6))
        with pytest.raises(OSError):
            list(stream.windows(5))
        with pytest.raises(OSError):
            stream.close()

    @pytest.mark.parametrize("ending", ["kill", "exit"])
    def test_a_process_that_ends(self, tmp_path, ending):
        """Killed, it leaves whole files; at its end, all that came is written."""
        code = f"""
import glob, itertools, sys, time
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_stream import packet
import dasrust as dc
def source():
    for second in itertools.count():
        yield packet(second)
        time.sleep(0.005)
stream = dc.stream(source(), keep=3600)
stream.save({str(tmp_path)!r}, time=2)
while len(glob.glob({str(tmp_path / "*.h5")!r})) < 5:
    time.sleep(0.01)
print(len(stream.spool()), flush=True)
if {ending!r} == "kill":
    time.sleep(100)
"""
        process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
        assert process.stdout.readline() == b"1\n"
        if ending == "kill":
            process.kill()
        assert process.wait(60) == (-signal.SIGKILL if ending == "kill" else 0)
        files = [name for name in os.listdir(tmp_path) if name.endswith(".h5")]
        whole = [name for name in files if not name.startswith(".")]
        assert len(whole) >= 5
        patches = [p for name in whole for p in dc.read(tmp_path / name)]
        (patch,) = dc.spool(patches).chunk(time=None)
        assert np.array_equal(patch.data, np.arange(len(patch.data)))
        assert len(dc.spool(tmp_path)) == len(whole)
        assert ending == "kill" or files == whole
