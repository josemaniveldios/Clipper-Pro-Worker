"""Highlight detection combining rolling z-score audio RMS spikes and Twitch chat velocity surges."""
from __future__ import annotations

from typing import Any

from .utils import LAST, SR, WIN, sh


def audio_rms(path: str):
    """Mono PCM -> RMS per 0.5s window."""
    import numpy as np

    raw = sh(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    n = int(SR * WIN)
    if len(x) < n:
        return np.array([], dtype=np.float32)
    x = x[: len(x) // n * n].reshape(-1, n)
    return np.sqrt((x ** 2).mean(axis=1) + 1e-12)


def rolling_z(v, floor: float):
    """Smoothed (2s) value vs. rolling 60s median baseline, in std-devs."""
    import numpy as np

    k = int(60 / WIN)
    base = np.array([np.median(v[max(0, i - k): i + 1]) for i in range(len(v))])
    return (np.convolve(v, np.ones(4) / 4, "same") - base) / max(float(np.std(v)), floor)


def score_series(rms, chat=None, wc: float = 0.4):
    """Compute combined z-score curve from audio RMS array and optional chat/hype window counts."""
    import numpy as np

    z = rolling_z(20 * np.log10(np.maximum(rms, 1e-12)), 1.0)
    if chat is not None:
        c = np.zeros(len(rms), dtype=np.float64)
        m = min(len(rms), len(chat))
        c[:m] = chat[:m]
        zc = rolling_z(np.log1p(c), 0.25)  # log tames huge bursts
        # either signal can trigger alone (chat discounted 20%: raids/emote spam); agreement adds a bonus
        z = np.maximum(z, 0.8 * zc) + wc * np.maximum(0, np.minimum(z, zc))
    return z


def find_moments(
    path: str,
    start: float = 0.0,
    max_n: int = 5,
    min_gap: float = 25,
    thresh: float = 2.5,
    chat: Any = None,
    wc: float = 0.4,
    rms_override: Any = None,
) -> list[tuple[float, int]]:
    """Audio loudness spikes, optionally combined with chat-rate surges. chat = msgs per 0.5s window."""
    import numpy as np

    r = rms_override if rms_override is not None else audio_rms(path)
    LAST.update(windows=len(r), maxz=0.0)
    if len(r) < 10:
        return []
    z = score_series(r, chat=chat, wc=wc)
    s0 = int(max(start, 8) / WIN)
    LAST["maxz"] = float(z[s0:].max()) if len(z) > s0 else 0.0
    picks: list[tuple[float, int]] = []
    for i in np.argsort(-z):
        t = float(i * WIN)
        if t < max(start, 8) or z[i] < thresh:
            continue
        if all(abs(t - p[0]) >= min_gap for p in picks):
            picks.append((t, int(min(99, 40 + float(z[i]) * 15))))
        if len(picks) >= max_n:
            break
    return sorted(picks)
