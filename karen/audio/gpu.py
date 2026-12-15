"""GPU telemetry and a conservative thermal guard. Read-only: never changes clocks, power limits or fans."""

import csv
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

QUERY = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks_throttle_reasons.active"
HW_BITS = 0x08 | 0x40 | 0x80  # HW slowdown, HW thermal slowdown, HW power brake (SW bits are logged only:
#                               this laptop reports SW thermal/power-cap as active even when idle at 47 C)


class ThermalStop(RuntimeError):
    """Raised when the GPU stays too hot or the hardware reports thermal slowdown."""


def sample() -> dict | None:
    """One nvidia-smi reading, or None if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip().split(",")
        t, u, mu, mt, p, r = (x.strip() for x in out)
        return {"temp_c": float(t), "util_pct": float(u), "vram_used_mb": float(mu), "vram_total_mb": float(mt),
                "power_w": float(p), "throttle": int(r, 16)}
    except Exception:
        return None


@dataclass
class ThermalPolicy:
    pause_c: float = 78.0  # pause (cool down) at or above this
    resume_c: float = 70.0  # continue once at or below this
    stop_c: float = 83.0  # checkpoint and stop at or above this
    max_pause_s: float = 900.0  # stop if cooling takes longer than this in total
    hw_slowdown_stops: bool = True  # stop if the hardware reports thermal/power slowdown for 3 checks in a row

    def to_dict(self):
        return dict(self.__dict__)


class Guard:
    """Call `check()` every few training steps. Pauses when hot, raises ThermalStop when unsafe.
    Optionally logs telemetry to a CSV from a background thread."""

    def __init__(self, policy: ThermalPolicy | None = None, log_path: Path | None = None, interval_s: float = 2.0,
                 sampler=sample, sleep=time.sleep):
        self.policy, self.sampler, self.sleep = policy or ThermalPolicy(), sampler, sleep
        self.max_temp, self.paused_s, self.pauses, self._hw = 0.0, 0.0, 0, 0
        self.log_path, self.interval, self._stop = log_path, interval_s, threading.Event()
        self._thread = None

    def check(self):
        s = self.sampler()
        if s is None:
            return None
        self.max_temp = max(self.max_temp, s["temp_c"])
        self._hw = self._hw + 1 if s["throttle"] & HW_BITS else 0
        if s["temp_c"] >= self.policy.stop_c:
            raise ThermalStop(f"GPU at {s['temp_c']:.0f} C >= stop limit {self.policy.stop_c:.0f} C")
        if self.policy.hw_slowdown_stops and self._hw >= 3:
            raise ThermalStop(f"hardware slowdown reported (throttle mask {s['throttle']:#x})")
        if s["temp_c"] >= self.policy.pause_c:
            self.pauses += 1
            while s and s["temp_c"] > self.policy.resume_c:
                if self.paused_s > self.policy.max_pause_s:
                    raise ThermalStop(f"GPU did not cool below {self.policy.resume_c:.0f} C within budget")
                self.sleep(5)
                self.paused_s += 5
                s = self.sampler()
        return s

    def start(self):
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["t_unix", "temp_c", "util_pct", "vram_used_mb", "power_w", "throttle_mask"])
            while not self._stop.is_set():
                s = self.sampler()
                if s:
                    self.max_temp = max(self.max_temp, s["temp_c"])
                    w.writerow([round(time.time(), 1), s["temp_c"], s["util_pct"], s["vram_used_mb"], s["power_w"],
                                hex(s["throttle"])])
                    f.flush()
                self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        return {"policy": self.policy.to_dict(), "max_temp_c": self.max_temp, "pauses": self.pauses,
                "paused_s": self.paused_s}
