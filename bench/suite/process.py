"""Operating-system counters for a running engine, read per phase from outside it."""
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

ATTACH_TRIES = 5


def counter_available():
    """Whether this host lets `perf stat` count user-mode instructions of a child."""
    if not shutil.which("perf"):
        return False
    run = subprocess.run(["perf", "stat", "-x,", "-e", "instructions:u", "true"], capture_output=True, text=True)
    return run.returncode == 0 and any(
        line.split(",")[0].isdigit() for line in run.stderr.splitlines() if "instructions" in line)


class Phase:
    """Measures one process between `__enter__` and `__exit__`.

    `cpu_s` is the process's CPU clock, which counts every thread, exited ones included,
    in nanoseconds. `instructions` comes from `perf stat` attached to the process and is
    absent on a host without a performance counter.
    """

    def __init__(self, pid, counter=True):
        self.pid, self.counter = pid, counter
        self.metrics = {}

    def _cpu_ns(self):
        return time.clock_gettime_ns((~self.pid << 3) | 2)  # the kernel's clock id for a process's CPU time

    def __enter__(self):
        try:  # restart the peak-RSS high-water mark
            Path(f"/proc/{self.pid}/clear_refs").write_text("5")
        except OSError:
            pass
        self.stat = None
        for attempt in range(ATTACH_TRIES if self.counter else 0):
            try:
                self._attach()
                break
            except RuntimeError:
                # A thread that exits while perf attaches fails the attach (ESRCH).
                # Nothing is measured yet, so attaching again loses nothing.
                self._detach()
                if attempt == ATTACH_TRIES - 1:
                    raise
        self.start_ns = self._cpu_ns()
        return self

    def _attach(self):
        # perf starts with its events disabled and enables them on command, so the
        # measured interval starts when `enable` is acknowledged.
        self.dir = tempfile.TemporaryDirectory(prefix="bench-perf-")
        ctl, ack, self.out, self.log = (os.path.join(self.dir.name, n) for n in ("ctl", "ack", "out.csv", "perf.log"))
        os.mkfifo(ctl)
        os.mkfifo(ack)
        with open(self.log, "w") as log:
            self.stat = subprocess.Popen(
                ["perf", "stat", "-x,", "-e", "instructions:u", "-p", str(self.pid), "-D", "-1",
                 "--control", f"fifo:{ctl},{ack}", "-o", self.out],
                stdout=subprocess.DEVNULL, stderr=log)
        self.ctl, self.ack = open(ctl, "w"), open(ack)
        self._command("enable")

    def _detach(self):
        if self.stat.poll() is None:
            self.stat.send_signal(signal.SIGINT)
        self.stat.wait(timeout=10)
        self.ctl.close()
        self.ack.close()
        self.dir.cleanup()
        self.stat = None

    def _command(self, name):
        self.ctl.write(name + "\n")
        self.ctl.flush()
        reply = self.ack.readline()
        if reply.strip("\0\n") != "ack":  # perf terminates each ack with NUL
            raise RuntimeError(f"perf did not acknowledge {name}: {Path(self.log).read_text()[-300:]!r}")

    def __exit__(self, *exc):
        m = self.metrics
        m["cpu_s"] = (self._cpu_ns() - self.start_ns) / 1e9
        if self.stat:
            self._command("disable")
            self.stat.send_signal(signal.SIGINT)
            self.stat.wait(timeout=10)
            lines = Path(self.out).read_text().splitlines()
            self._detach()
            for line in lines:
                parts = line.split(",")
                if len(parts) > 2 and parts[0].isdigit() and parts[2].startswith("instructions"):
                    m["instructions"] = int(parts[0])
        for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                m["peak_rss_bytes"] = int(line.split()[1]) * 1024
        return False
