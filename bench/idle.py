"""
The shared box's idle check, for the long bench scripts: no other test,
build or ledger process, and a one-minute load under 2.

With DASO3_BENCH_ANYWAY set (a smoke run on a busy box) nothing waits; the
load is still recorded, and the report refuses what it should.
"""

import os
import re
import subprocess
import time

BUSY_NAMES = ("pytest", "cargo", "maturin", "rustc")
# A python process running pytest or the ledger: matched from its first
# argument, so a shell whose script merely mentions them does not count.
BUSY_ARGS = re.compile(r"\S*python[0-9.]*( -\S+)* (-m pytest|\S*bench/run\.py)")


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
    while not os.environ.get("DASO3_BENCH_ANYWAY"):
        others = busy()
        if not others and (load() < 2 or not need_load):
            break
        log(f"not idle (load {load()}): {others[:4]}")
        time.sleep(600 if others else 60)
    return load()
