"""Low-resource execution profile: thread caps, host-memory guard and a persistent resource log.

Read-only with respect to the system: it only reads /proc and nvidia-smi and never changes swap, drivers or limits.
"""

import csv
import os
import threading
import time
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
DEFAULT_THREADS = 2


class ResourceStop(RuntimeError):
    """Host memory pressure is too high to continue safely."""


def apply_env_limits(n: int | None = None):
    """Cap BLAS/OpenMP/numba threads. Must run before numpy/numba are imported to affect them fully;
    `apply_runtime_limits` covers libraries that are already loaded."""
    n = n or int(os.environ.get("KAREN_AUDIO_THREADS", DEFAULT_THREADS))
    for v in THREAD_VARS:
        os.environ[v] = str(n)
    return n


def apply_runtime_limits(n: int | None = None):
    n = n or int(os.environ.get("KAREN_AUDIO_THREADS", DEFAULT_THREADS))
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:
        pass
    import sys
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(n)
    return n


def meminfo_mb() -> dict:
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            d[k] = int(v.split()[0]) / 1024
    return {"available_mb": d["MemAvailable"], "total_mb": d["MemTotal"],
            "swap_used_mb": d["SwapTotal"] - d["SwapFree"]}


def psi_memory() -> dict | None:
    """Kernel pressure-stall information (share of time tasks stalled on memory). None if unsupported."""
    try:
        out = {}
        for line in Path("/proc/pressure/memory").read_text().splitlines():
            kind, *kv = line.split()
            out[kind] = float(dict(x.split("=") for x in kv)["avg10"])
        return out
    except Exception:
        return None


def cpu_temp_c() -> float | None:
    """CPU package temperature from the coretemp hwmon (read-only); None if unavailable."""
    try:
        for d in Path("/sys/class/hwmon").glob("hwmon*"):
            if (d / "name").read_text().strip() == "coretemp":
                return int((d / "temp1_input").read_text()) / 1000
    except Exception:
        pass
    return None


def process_rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return 0.0


class ResourceGuard:
    """check() raises ResourceStop when MemAvailable is low or memory pressure (PSI some avg10) is high.
    With a log path, a background thread appends a CSV row every `interval_s`."""

    def __init__(self, min_available_mb=1200.0, max_psi_some=20.0, log_path: Path | None = None, interval_s=5.0,
                 gpu_sampler=None, max_cpu_c=92.0):
        self.min_available_mb, self.max_psi_some, self.max_cpu_c = min_available_mb, max_psi_some, max_cpu_c
        self.max_cpu_seen, self._hot = 0.0, 0
        self.log_path, self.interval, self.gpu_sampler = log_path, interval_s, gpu_sampler
        self.min_seen_mb, self.max_psi_seen, self.peak_rss_mb = float("inf"), 0.0, 0.0
        self._stop, self._thread = threading.Event(), None

    def _observe(self):
        m, p, rss = meminfo_mb(), psi_memory(), process_rss_mb()
        self.min_seen_mb = min(self.min_seen_mb, m["available_mb"])
        self.peak_rss_mb = max(self.peak_rss_mb, rss)
        if p:
            self.max_psi_seen = max(self.max_psi_seen, p["some"])
        return m, p, rss

    def check(self):
        m, p, rss = self._observe()
        if m["available_mb"] < self.min_available_mb:
            raise ResourceStop(f"MemAvailable {m['available_mb']:.0f} MB < limit {self.min_available_mb:.0f} MB")
        t = cpu_temp_c()
        if t is not None:
            self.max_cpu_seen = max(self.max_cpu_seen, t)
            self._hot = self._hot + 1 if t >= self.max_cpu_c else 0
            if self._hot >= 3:  # sustained, not a single spike
                raise ResourceStop(f"CPU package at {t:.0f} C >= {self.max_cpu_c:.0f} C for 3 checks")
        if p and p["some"] > self.max_psi_some:
            raise ResourceStop(f"memory pressure (PSI some avg10) {p['some']:.1f} > limit {self.max_psi_some:.1f}")

    def start(self):
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["t_unix", "mem_available_mb", "swap_used_mb", "psi_some_avg10", "proc_rss_mb", "cpu_temp_c", "gpu_temp_c",
                            "gpu_vram_used_mb"])
            while not self._stop.is_set():
                m, p, rss = self._observe()
                g = self.gpu_sampler() if self.gpu_sampler else None
                w.writerow([round(time.time(), 1), round(m["available_mb"]), round(m["swap_used_mb"]),
                            p["some"] if p else "", round(rss), cpu_temp_c() or "", g["temp_c"] if g else "", g["vram_used_mb"] if g else ""])
                f.flush()
                self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        return {"min_available_mb_limit": self.min_available_mb, "max_psi_some_limit": self.max_psi_some,
                "min_available_mb_seen": None if self.min_seen_mb == float("inf") else round(self.min_seen_mb),
                "max_psi_some_seen": self.max_psi_seen, "max_cpu_c_limit": self.max_cpu_c, "max_cpu_c_seen": self.max_cpu_seen, "peak_process_rss_mb": round(self.peak_rss_mb)}
