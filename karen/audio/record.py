"""Bounded, explicitly activated microphone capture. Nothing is saved unless the caller asks for it."""

import numpy as np

MAX_SECONDS = 30.0


class MicrophoneError(RuntimeError):
    """Microphone missing, blocked or PortAudio unavailable."""


def record(duration: float, sr: int = 16000, device=None, log=print, sd=None) -> np.ndarray:
    """Record `duration` seconds of mono audio once, after the caller has explicitly requested it.
    `sd` lets tests inject a fake sounddevice module; automated tests never touch a real microphone."""
    if not 0 < duration <= MAX_SECONDS:
        raise ValueError(f"duration must be in (0, {MAX_SECONDS:g}] seconds")
    try:
        if sd is None:
            import sounddevice as sd
        if device is None and sd.default.device[0] < 0 and not [d for d in sd.query_devices() if d["max_input_channels"] > 0]:
            raise MicrophoneError("no input device found")
        log(f"recording {duration:g} s ... speak now")
        buf = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32", device=device)
        sd.wait()
        log("recording stopped")
    except MicrophoneError:
        raise
    except Exception as exc:  # missing PortAudio library, no device, permission denied
        raise MicrophoneError(f"cannot record from the microphone: {exc}") from exc
    return buf[:, 0].copy()
