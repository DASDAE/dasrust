"""Small Python value checks, warning/history handling and a stream's source."""

import atexit
import inspect
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path

import dascore
import numpy as np

_LIBRARIES = tuple(str(Path(x).parent) for x in (inspect.getfile(dascore), __file__))


def is_range(value):
    """Whether a selector is a pair of bounds."""
    return isinstance(value, tuple) and len(value) == 2


def fully_open(value):
    """Whether both ends of a range leave their bound unspecified."""
    return is_range(value) and all(item is None or item is ... for item in value)


def is_temporal(dtype):
    """Whether a dtype carries time or duration units."""
    return np.dtype(dtype).kind in "Mm"


def maybe_add_history_str(attrs, history):
    """Append an operation when history recording is enabled."""
    if history and dascore.get_config().patch_history != "disabled":
        return attrs.update(history=[*attrs.history, history])
    return attrs


def warn(message, category):
    """Warn at the first line outside dascore and dasrust."""
    warnings.warn(message, category, skip_file_prefixes=_LIBRARIES)


def feed(stream, packets):
    """Push a source's packets in a thread of its own until it ends.

    A thread that runs Rust code as the interpreter ends crashes it. So the
    thread is Python's, which may wait in the source then, and one that does
    not wait is given the time to end.
    """

    def end():
        stream._end()
        thread.join(timeout=1)

    thread = threading.Thread(target=_read, args=(stream, packets, end), daemon=True)
    atexit.register(end)
    thread.start()


def _read(stream, packets, end):
    error = None
    try:
        while True:
            stream.push(next(packets))
    except StopIteration:
        pass
    except BaseException as raised:
        error = raised.with_traceback(raised.__traceback__.tb_next)
    stream._end(error)
    atexit.unregister(end)
    # an error's frames lead back to this one, which would keep the stream
    del stream, packets, end, error


@contextmanager
def suppress_warnings(category=Warning, message=None, action="ignore", record=False):
    """Apply a warning filter only while the caller's context is active."""
    configure = warnings.simplefilter if message is None else warnings.filterwarnings
    options = {"category": category}
    if message is not None:
        options["message"] = message
    with warnings.catch_warnings(record=record) as caught:
        configure(action, **options)
        yield caught
