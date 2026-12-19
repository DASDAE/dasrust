"""
The shared box's idle check, for the long bench scripts: no other test or
build process, and a one-minute load under 2. One bench script runs at a
time: the first wait takes a lock every worktree shares, held for the
script's life, so a second script waits on it rather than on the first.

With DASRUST_BENCH_ANYWAY set (a smoke run on a busy box) nothing waits and
no lock is taken; the load is still recorded, and the report refuses what
it should.
"""

import fcntl
import os
import re
import subprocess
import time
from pathlib import Path

BUSY_NAMES = ("pytest", "cargo", "maturin", "rustc")
# A python process running pytest: matched from its first argument, so a
# shell whose script merely mentions it does not count. Another bench script
# is not counted: the lock keeps it waiting, so counting it would deadlock.
BUSY_ARGS = re.compile(r"\S*python[0-9.]*( -\S+)* -m pytest")
# Outside the repository, so the worktrees share it.
LOCK = Path.home() / ".cache" / "dasrust" / "bench.lock"
_held = None


def _hold_lock(log) -> None:
    """Take the one bench lock for this process's life, once."""
    global _held
    if _held is not None:
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another bench script holds the bench lock; waiting for it")
        fcntl.flock(handle, fcntl.LOCK_EX)
    _held = handle


def _ours() -> set[int]:
    """The pids of this process and its descendants."""
    out = subprocess.run(
        ["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, check=True
    ).stdout
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        pid, ppid = map(int, line.split())
        children.setdefault(ppid, []).append(pid)
    ours, todo = set(), [os.getpid()]
    while todo:
        pid = todo.pop()
        ours.add(pid)
        todo.extend(children.get(pid, ()))
    return ours


def busy() -> list[str]:
    """The other processes keeping the box busy, as `pid args` lines."""
    ours = _ours()
    found = []
    for name in BUSY_NAMES:
        out = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
        found += [f"{x} {name}" for x in out.stdout.split() if int(x) not in ours]
    out = subprocess.run(
        ["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=True
    ).stdout
    for line in out.splitlines():
        pid, _, args = line.strip().partition(" ")
        if BUSY_ARGS.match(args) and int(pid) not in ours:
            found.append(f"{pid} {args[:120]}")
    return found


def load() -> float:
    """The one-minute load average."""
    return round(os.getloadavg()[0], 2)


def wait_idle(log=print, need_load: bool = True) -> float:
    """
    Return the load once the box is idle: another process means a ten-minute
    wait, and with need_load a load of 2 or more with none (often our own
    last run) a minute.
    """
    if not os.environ.get("DASRUST_BENCH_ANYWAY"):
        _hold_lock(log)
    while not os.environ.get("DASRUST_BENCH_ANYWAY"):
        others = busy()
        if not others and (load() < 2 or not need_load):
            break
        log(f"not idle (load {load()}): {others[:4]}")
        time.sleep(600 if others else 60)
    return load()
