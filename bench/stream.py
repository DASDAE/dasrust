"""
What a stream costs: the processor time an hour of a network's data takes, as
a part of that hour, the time of each call, and the memory beside the bare
samples.

    python bench/stream.py network   # 300 channels of 100 Hz, packets of 1 s
    python bench/stream.py uneven    # the same, each packet up to 50 us off
    python bench/stream.py cable     # 2,000 channels of 1 kHz, packets of 1 s

The data come as messages in DASCore's Arrow format, made before they are
timed but for their dates, as fast as the stream takes them.
"""

import io
import sys
import time

import numpy as np

import dasrust as dc

START = np.datetime64("2024-01-01T00:00:00", "ns")
SECOND = 1_000_000_000


def messages(channels, rows, rate):
    """One message of a second for each channel, starting at `START`."""
    coord = dc.get_coord(start=START, step=(1, rate), shape=rate)
    rng = np.random.default_rng(0)
    for channel in range(channels):
        data = rng.normal(size=(rows, rate)).astype("f4")
        coords = {"distance": np.arange(rows), "time": coord}
        attrs = {"network": "XX", "station": f"S{channel:03d}"}
        patch = dc.Patch(
            data=data, coords=coords, dims=("distance", "time"), attrs=attrs
        )
        message = io.BytesIO()
        dc.write(patch, message, "DASARROW", stream=True)
        yield message.getvalue()


def redated(message, later):
    """The message `later` nanoseconds later: its start is digits in its text."""
    start = START.astype("i8")
    return message.replace(b"%d" % start, b"%d" % (start + later), 1)


def resident():
    """The memory in use, in MB."""
    with open("/proc/self/statm") as stat:
        return int(stat.read().split()[1]) * 4096 / 1e6


def timed(function):
    """What a call gives, and the seconds it takes."""
    start = time.perf_counter()
    out = function()
    return out, time.perf_counter() - start


def run(channels, rows, rate, keep, seconds, off=0):
    """Give a stream `seconds` of data while a loop takes its windows."""
    packets = list(messages(channels, rows, rate))
    shifts = np.random.default_rng(1).integers(-off, off + 1, (seconds, channels))
    before = resident()
    stream = dc.stream(keep=keep)
    windows = stream.windows(30, 10, wait=1)
    push, making, taking, count = [], 0.0, [], 0
    busy = time.process_time()
    for second in range(seconds):
        for packet, shift in zip(packets, shifts[second], strict=True):
            start = time.process_time()
            packet = redated(packet, second * SECOND + shift)
            making += time.process_time() - start
            push.append(timed(lambda packet=packet: stream.push(packet))[1])
        if second >= 31 and (second - 31) % 20 == 0:
            window, took = timed(lambda: [patch.data for patch in next(windows)])
            count += len(window)
            taking.append(took)
    busy = time.process_time() - busy - making
    del window, packet
    held = resident() - before
    samples = channels * rows * rate * 4 * min(keep, seconds) / 1e6
    spool, took = timed(stream.spool)
    assert count == channels * len(taking)
    assert len(spool) == channels
    print(f"processor time: {100 * busy / seconds:.2f} % of the data's")
    print(f"push: {np.median(push) * 1e6:.0f} us, longest {max(push) * 1e3:.1f} ms")
    print(f"a window of 30 s, read: {np.median(taking) * 1e3:.0f} ms")
    print(f"stream.spool(): {took:.2f} s")
    print(f"memory: {held:.0f} MB for {samples:.0f} MB of samples")


NETWORK = {"channels": 300, "rows": 1, "rate": 100, "keep": 3600, "seconds": 4500}
CASES = {
    "network": NETWORK,
    "uneven": {**NETWORK, "off": 50_000},
    "cable": {"channels": 1, "rows": 2000, "rate": 1000, "keep": 240, "seconds": 400},
}

if __name__ == "__main__":
    run(**CASES[sys.argv[1]])
