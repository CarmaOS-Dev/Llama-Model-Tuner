# core/load_watchdog.py
"""Progress watchdog for slow model loads.

llama-server prints nothing while it copies the weights to the GPUs: loading Qwen4-35B (21 GB on the
GPUs) from a SATA QLC SSD took 2.5 minutes with the file partly cached and more than 7.5 minutes cold,
with no log line in between. A fixed wall-clock timeout cannot tell such a load from a hung one, and
the Tuning Wizard used to read a timed-out load as "did not fit".

The watchdog instead asks whether the server process is still doing something:
  * page faults: mmap loads read the weights through page faults, which psutil's io_counters do not
    see on Windows (verified: 400 MiB touched through mmap = 0 read bytes, ~107k page faults);
  * read bytes, for non-mmap load modes (-lm read / direct I/O);
  * CPU time and resident memory;
  * new log output (counted by the caller).
A load is only declared stalled after STALL_SECONDS without any of these, or when it exceeds
MAX_LOAD_SECONDS in total.
"""

import time

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:  # pragma: no cover - psutil is an optional dependency
    psutil = None
    PSUTIL_AVAILABLE = False

STALL_SECONDS = 120
MAX_LOAD_SECONDS = 30 * 60
POLL_INTERVAL_MS = 5000
REPORT_EVERY_SECONDS = 60

# Minimum change between two samples that counts as progress
_MIN_CPU_SECONDS = 0.05
_MIN_RSS_BYTES = 1024 * 1024


class ProcessActivityProbe:
    """Sums activity counters of a process and all its descendants.

    On Windows the launcher starts llama-server through a .bat file, so the PID QProcess reports is
    cmd.exe; the server is one of its children.
    """

    def __init__(self, pid):
        self.pid = pid

    def sample(self):
        """Returns a dict of summed counters, or None when nothing can be measured."""
        if not PSUTIL_AVAILABLE or not self.pid:
            return None
        try:
            root = psutil.Process(self.pid)
            procs = [root] + root.children(recursive=True)
        except (psutil.Error, OSError):
            return None
        totals = {'cpu': 0.0, 'faults': 0, 'read_bytes': 0, 'rss': 0, 'procs': 0}
        for proc in procs:
            try:
                with proc.oneshot():
                    times = proc.cpu_times()
                    totals['cpu'] += times.user + times.system
                    mem = proc.memory_info()
                    totals['rss'] += mem.rss
                    totals['faults'] += getattr(mem, 'num_page_faults', 0)  # Windows only
                    try:
                        io = proc.io_counters()
                        totals['read_bytes'] += io.read_bytes
                    except (psutil.Error, AttributeError, NotImplementedError):
                        pass
                totals['procs'] += 1
            except (psutil.Error, OSError):
                continue
        return totals if totals['procs'] else None


def is_progress(previous, current):
    """True when the counters moved enough between two samples to count as work being done."""
    if previous is None or current is None:
        return True  # nothing to compare: never call a load stalled on missing data
    if current['procs'] != previous['procs']:
        return True
    return (current['faults'] > previous['faults']
            or current['read_bytes'] > previous['read_bytes']
            or current['cpu'] - previous['cpu'] >= _MIN_CPU_SECONDS
            or abs(current['rss'] - previous['rss']) >= _MIN_RSS_BYTES)


class LoadWatchdog:
    """Decides, from periodic samples, whether a model load is progressing, stalled or too long.

    Qt-free so it can be unit tested; MainWindow feeds it from a QTimer.
    """

    OK = 'ok'
    STALLED = 'stalled'
    OVER_LIMIT = 'over_limit'

    def __init__(self, stall_seconds=STALL_SECONDS, max_seconds=MAX_LOAD_SECONDS,
                 report_every=REPORT_EVERY_SECONDS, now=None):
        self.stall_seconds = stall_seconds
        self.max_seconds = max_seconds
        self.report_every = report_every
        start = time.monotonic() if now is None else now
        self.started = start
        self.last_progress = start
        self.last_report = start
        self._last_sample = None
        self._last_output = 0
        self.measurable = None  # becomes False when the process counters cannot be read

    def elapsed(self, now=None):
        return (time.monotonic() if now is None else now) - self.started

    def idle_for(self, now=None):
        return (time.monotonic() if now is None else now) - self.last_progress

    def tick(self, sample, output_count, now=None):
        """Feeds one sample. Returns OK, STALLED or OVER_LIMIT."""
        now = time.monotonic() if now is None else now
        if sample is not None:
            self.measurable = True
        elif self.measurable is None:
            self.measurable = False

        progressed = output_count != self._last_output
        self._last_output = output_count
        if sample is not None:
            # The first sample has no predecessor: it only becomes the baseline
            progressed = progressed or (self._last_sample is not None and is_progress(self._last_sample, sample))
            self._last_sample = sample
        elif not self.measurable:
            progressed = True  # no psutil: only the total limit applies

        if progressed:
            self.last_progress = now
        if now - self.started > self.max_seconds:
            return self.OVER_LIMIT
        if now - self.last_progress > self.stall_seconds:
            return self.STALLED
        return self.OK

    def should_report(self, now=None):
        """True about once per report interval, for 'still loading' messages."""
        now = time.monotonic() if now is None else now
        if now - self.last_report >= self.report_every:
            self.last_report = now
            return True
        return False


def format_duration(seconds):
    seconds = int(max(0, seconds))
    minutes, secs = divmod(seconds, 60)
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"
