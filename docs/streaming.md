# Live data

`dc.stream` keeps the last minutes or hours of live data and hands them out as ordinary spools: all that it holds, each complete window as it passes, and files in a folder. This runs as it stands; the example data play the recorder:

```python
import io

import dasrust as dc


def messages():
    """The example data, a second in each message."""
    for patch in dc.spool(dc.get_example_patch()).chunk(time=1):
        message = io.BytesIO()
        dc.write(patch, message, "DASARROW", stream=True)
        yield message.getvalue()


with dc.stream(messages(), keep=60) as stream:
    for window in stream.windows(time=2, overlap=1, wait=1):
        for patch in window:
            print(patch.get_coord("time").min(), patch.data.std())
```

The first argument is anything that gives patches, or messages that each hold a patch in DASCore's Arrow format, one after another. With ZeroMQ, for a network or a cable, and with files:

```python
import zmq

socket = zmq.Context().socket(zmq.SUB)
socket.connect("tcp://recorder:5555")
socket.subscribe("")

with dc.stream(iter(socket.recv, None), keep=3600) as stream:
    stream.save("recordings")
    for window in stream.windows(time=30, overlap=10):
        ...
```

For messages in another format, write a function that makes a patch of one: `dc.stream(map(decode, messages), keep=3600)`.

## What it gives

- `stream.windows(time, overlap, wait=10)`: a spool for each window, once, from the oldest that is kept.
- `stream.spool()`: all that is kept now, a patch for each channel and each stretch without a gap.
- `stream.save(folder, time=60)`: a file for each minute of data. `dc.spool(folder).update()` reads those written so far, also from another program.
- `stream.push(packet)`: adds a packet from a loop of your own, in place of the first argument. Any thread may call it.

Lengths are seconds, timedeltas or quantities of time.

## The rules

- **Now is the newest sample of any channel.** The stream keeps the `keep` seconds before it, and gives a window when it is `wait` seconds past the window's end. So `wait` has to cover the longest that a sample is on its way: the length of its packet, the delays of the network, and how far the channels' clocks are apart.
- **Later packets** are kept and saved, but their window does not come again. One older than all that is kept, or dated more than ten minutes after this computer's clock, is left out with a warning.
- **Windows** start at whole multiples of `time - overlap`, so they are the same after a restart. Each holds the channels that have all of its samples; one that no channel fills does not come. A sample is in the window that its own time lies in, so windows that follow one another neither lose nor repeat one; where a channel's clock jitters or drifts, one window may have a sample more than the next, and the last one before a gap or the end may lack a sample or not come.
- **The stream does not wait for your loop.** Windows that leave it while the loop is busy are passed over, with a warning that counts them. `keep` must be at least twice `time + wait`; to play a recording at full speed, make it as long as the recording.
- **Packets are joined as `chunk(time=None)` joins them.** An attr that differs from packet to packet, such as a counter, is an error: leave it out when you make the patches. Packets that overlap should hold the same samples; where they don't, either may win.
- **The end.** When the source ends, or after `stream.close()`, the loop gets the windows left and `save` writes the rest. An error in the source is raised in the loop, after the windows left. A stream that is not closed, by `with` or by `stream.close()`, goes on in the background.
- **Files** hold every sample that comes in, a late one in the file of when it came. Packets that can't be joined, as where an attr differs, are written as they came. A crash loses at most what came since the last file. If the folder can't be written as fast as the data come, that is an error, and it ends the stream: the loop raises it, or the end of `with`.
