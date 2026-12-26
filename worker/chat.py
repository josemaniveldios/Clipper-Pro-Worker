"""Twitch IRC read-only chat listener, hype emote/keyword scoring, and VOD chat log loader."""
from __future__ import annotations

import json
import random
import re
import socket
import ssl
import threading
import time
from typing import Iterable

from .utils import WIN

# High-energy bilingual chat emotes & keywords that signal clip-worthy hype moments
HYPE_TOKENS = {
    "pog", "poggers", "pogchamp", "clip", "clipit", "clipthat", "lmao", "lmfao", "kekw", "omegalul",
    "lul", "lulw", "nooo", "noooo", "wtf", "omg", "omfg", "clutch", "insane", "crazy", "god", "goat",
    "rip", "f", "gol", "golazo", "jaja", "jajaja", "jajajaja", "xd", "locura", "brutal", "epico",
    "épico", "bestia", "fuego", "sheesh", "w", "www", "cinematic", "cinema", "bro", "ayooo",
}

HYPE_PATTERN = re.compile(
    r"\b(?:"
    r"pog\w*|clip\w*|lmf?ao|kekw|omegalul|lulw?|no{3,}|wtf|omg|omfg|clutch|insane|sheesh|"
    r"gol(?:azo)?|ja(?:ja){1,}|locura|brutal|[eé]pic[oa]|bestia|cinema"
    r")\b",
    re.IGNORECASE,
)


def is_hype_message(text: str) -> bool:
    """Return True if a chat message contains recognized hype emotes or reaction keywords."""
    if not text:
        return False
    if HYPE_PATTERN.search(text):
        return True
    # Also catch repeated exclamation / all-caps reaction bursts like "AAAAAH" or "WHAAAT"
    stripped = text.strip()
    if len(stripped) >= 5 and stripped.isupper() and sum(c.isalpha() for c in stripped) >= 4:
        return True
    return False


class Chat:
    """Anonymous read-only Twitch IRC listener (no login). Tries TLS (6697) first, then plain (6667)."""

    def __init__(
        self,
        channel: str,
        hosts: tuple[tuple[str, int, bool], ...] = (
            ("irc.chat.twitch.tv", 6697, True),
        ),
        ssl_ctx: ssl.SSLContext | None = None,
        auto_start: bool = True,
    ):
        self.t: list[float] = []
        self.hype_t: list[float] = []
        self.hosts = hosts
        clean_ch = re.sub(r"[^a-z0-9_]", "", (channel or "").lower().lstrip("#"))[:50]
        if not clean_ch:
            raise ValueError("Invalid Twitch channel name")
        self.ch = clean_ch
        self.ok = False
        self.err = ""
        self.ssl_ctx = ssl_ctx
        self._stop = threading.Event()
        if auto_start:
            threading.Thread(target=self.run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _record_message(self, payload: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        self.t.append(ts)
        if len(self.t) > 100000:
            self.t = self.t[-50000:]
        if is_hype_message(payload):
            self.hype_t.append(ts)
            if len(self.hype_t) > 50000:
                self.hype_t = self.hype_t[-25000:]

    def run(self) -> None:
        i = 0
        while not self._stop.is_set():
            host, port, tls = self.hosts[i % len(self.hosts)]
            s = None
            try:
                s = socket.create_connection((host, port), timeout=20)
                if tls:
                    s = (self.ssl_ctx or ssl.create_default_context()).wrap_socket(s, server_hostname=host)
                s.settimeout(300)
                s.sendall(
                    f"PASS SCHMOOPIIE\r\nNICK justinfan{random.randint(10000, 99999)}\r\nJOIN #{self.ch}\r\n".encode()
                )
                buf = b""
                while not self._stop.is_set():
                    d = s.recv(4096)
                    if not d:
                        raise ConnectionError("closed by the server")
                    *lines, buf = (buf + d).split(b"\r\n")
                    for line in lines:
                        if line.startswith(b"PING"):
                            s.sendall(b"PONG :tmi.twitch.tv\r\n")
                        elif b" 001 " in line:
                            self.ok, self.err = True, ""
                        elif b" PRIVMSG " in line:
                            parts = line.split(b" :", 1)
                            msg_text = parts[1].decode("utf-8", errors="ignore") if len(parts) > 1 else ""
                            self._record_message(msg_text)
            except (OSError, ssl.SSLError) as e:
                self.ok = False
                self.err = f"{'TLS' if tls else 'plain'} port {port}: {type(e).__name__}: {e}"[:160]
                i += 1
                time.sleep(3)
            finally:
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def counts(self, t0: float, n: int, lag: float):
        """Messages per window for video starting at wall-clock t0. Chat reacts ~lag s after the event."""
        import numpy as np

        a = np.array(self.t[-50000:], dtype=np.float64)
        if len(a) == 0:
            return np.zeros(n, dtype=np.float64)
        idx = ((a - lag - t0) / WIN).astype(int)
        base = np.bincount(idx[(idx >= 0) & (idx < n)], minlength=n).astype(np.float64)
        # Add weighted bonus for hype/emote messages (0.5 extra message weight per hype message)
        if self.hype_t:
            ha = np.array(self.hype_t[-25000:], dtype=np.float64)
            hidx = ((ha - lag - t0) / WIN).astype(int)
            hype = np.bincount(hidx[(hidx >= 0) & (hidx < n)], minlength=n).astype(np.float64)
            base = base + 0.5 * hype
        return base

    def velocity_10s(self, now: float | None = None) -> int:
        ts = time.time() if now is None else now
        return sum(1 for x in self.t[-3000:] if x > ts - 10)

    def hype_10s(self, now: float | None = None) -> int:
        ts = time.time() if now is None else now
        return sum(1 for x in self.hype_t[-1500:] if x > ts - 10)


def load_chat_log(p: str, n: int):
    """Offsets (seconds) from TwitchDownloaderCLI JSON, or a text file with one offset per line."""
    import numpy as np

    with open(p, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    weights: list[float] | None = None
    try:
        comments = json.loads(txt)["comments"]
        off = np.array([c["content_offset_seconds"] for c in comments], dtype=np.float64)
        weights = [1.5 if is_hype_message((c.get("message") or {}).get("body", "")) else 1.0 for c in comments]
    except Exception:
        off = np.array([float(x) for x in txt.split()], dtype=np.float64)
    idx = (off / WIN).astype(int)
    mask = (idx >= 0) & (idx < n)
    if weights is not None:
        w_arr = np.array(weights, dtype=np.float64)[mask]
        return np.bincount(idx[mask], weights=w_arr, minlength=n)
    return np.bincount(idx[mask], minlength=n).astype(np.float64)
