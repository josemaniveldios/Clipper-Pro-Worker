"""Shared utilities, atomic JSON I/O, FFmpeg escaping, validation, and subprocess helpers."""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any

OUT = os.environ.get("CLIPPER_OUT_DIR", "clips")
SR = 16000
WIN = 0.5
STATE = os.environ.get("CLIPPER_STATE_DIR", "state")
WIDE = f"{OUT}/wide"
THUMBS = f"{OUT}/thumbs"
LAST: dict[str, Any] = {}

NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


class ClipError(Exception):
    """Domain error raised for FFmpeg, stream capture, or rendering failures."""


def get_logger(name: str = "clipper.worker") -> logging.Logger:
    """Return a structured logger that writes concise timestamps to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = os.environ.get("CLIPPER_LOG_FORMAT", "plain").lower()
        if fmt == "json":
            handler.setFormatter(logging.Formatter(
                '{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)r}'
            ))
        else:
            handler.setFormatter(logging.Formatter(
                "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"
            ))
        logger.addHandler(handler)
        level_name = os.environ.get("CLIPPER_LOG_LEVEL", "INFO").upper()
        logger.setLevel(getattr(logging, level_name, logging.INFO))
    return logger


def sh(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
    """Run a subprocess capturing output and raising ClipError on failure."""
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode:
        err = r.stderr.decode(errors="replace")[-800:]
        raise ClipError(f"Error running {cmd[0]} (code {r.returncode}):\n{err}")
    return r


def read_json(path: str, default: Any = None) -> Any:
    """Read UTF-8 JSON file, returning default on missing/corrupt file."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {} if default is None else default


def write_json(path: str, data: Any) -> None:
    """Atomic UTF-8 JSON write so concurrent dashboard polling never sees partial files."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=None)
    os.replace(tmp, path)


def safe_tag(s: Any) -> str:
    """Sanitize channel/file names so output paths never break ffmpeg filters or URLs."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(s or "").strip()).strip("_")
    return cleaned[:48] or "clip"


def ffmpeg_escape_path(p: str) -> str:
    """Two-level escape for ffmpeg filtergraph options like ass=filename=...

    Handles Windows drive colons, backslashes, apostrophes, brackets, commas, and semicolons.
    """
    s = str(p).replace("\\", "/")
    # Level 1: option value escaping (backslash, colon, single-quote)
    s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    # Level 2: filtergraph syntax escaping
    s = (
        s.replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )
    return s


def duration(path: str) -> float:
    """Return media duration in seconds via ffprobe."""
    r = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path])
    return float(r.stdout.decode().strip())


def load_audio(path: str):
    """16 kHz mono float32 samples, the format faster-whisper accepts directly."""
    import numpy as np

    raw = sh(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768


def ass_time(t: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc."""
    t = max(0.0, float(t))
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def slug(url: str) -> str:
    """Extract clean channel slug from a stream URL."""
    return "".join(ch for ch in url.rstrip("/").split("/")[-1].lower() if ch.isalnum() or ch in "_-") or "stream"


def detect_platform(url: str) -> str:
    """Identify stream platform from URL."""
    low = (url or "").lower()
    if "twitch.tv" in low:
        return "twitch"
    if "kick.com" in low:
        return "kick"
    if "youtube.com" in low or "youtu.be" in low:
        return "youtube"
    return "custom"


def validate_public_url(url: str) -> str:
    """Validate an external http(s) URL, blocking SSRF (loopback/private/link-local) and flag injection."""
    clean_u = (url or "").strip()
    if not clean_u or clean_u.startswith("-") or re.search(r"[\x00-\x1f\x7f]", clean_u):
        raise ValueError("Invalid URL.")
    parsed = urllib.parse.urlparse(clean_u)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only valid http:// and https:// URLs are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs must not contain embedded credentials.")
    host = parsed.hostname.lower().rstrip(".")
    if (
        host == "localhost"
        or host.endswith((".localhost", ".local", ".internal"))
        or host in ("metadata.google.internal", "0.0.0.0")
    ):
        raise ValueError("Local or internal hostnames are not allowed.")
    if re.fullmatch(r"(?:0x[0-9a-f]+|\d+)", host, re.I):
        raise ValueError("Numeric IP hostnames are not allowed.")
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
            or (isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None)
        ):
            raise ValueError("Private, loopback, or link-local IP addresses are not allowed.")
    except ValueError as exc:
        if "not allowed" in str(exc):
            raise
    return clean_u


def norm_url(u: str) -> str:
    """Normalize a bare Twitch username or schemeless URL into a validated public https:// stream URL."""
    u = (u or "").strip()
    if u.startswith(("http://", "https://")):
        return validate_public_url(u)
    if re.fullmatch(r"@?[A-Za-z0-9_]{3,25}", u):
        return "https://twitch.tv/" + u.lstrip("@")
    if re.fullmatch(r"(www\.)?(twitch\.tv|kick\.com|youtube\.com|youtu\.be)/\S+", u, re.I):
        return validate_public_url("https://" + u)
    raise ValueError("Paste a channel URL like https://twitch.tv/name (or just the Twitch channel name)")


def cam_arg(s: str) -> tuple[float, float, float, float]:
    """Validate and parse normalized facecam coordinates 'x,y,w,h'."""
    parts = [v.strip() for v in str(s).split(",")]
    if len(parts) != 4:
        raise ValueError("Facecam must be 4 comma-separated numbers: x,y,w,h (e.g. 0,0,0.28,0.28)")
    try:
        x, y, w, h = (float(v) for v in parts)
    except ValueError:
        raise ValueError("Facecam coordinates must be numbers between 0 and 1: x,y,w,h")
    if not (0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError("Facecam coordinates out of range: x,y in [0,1), w,h in (0,1]")
    if x + w > 1.001 or y + h > 1.001:
        raise ValueError("Facecam box exceeds video frame (x+w and y+h must be <= 1)")
    return (x, y, min(w, 1.0 - x), min(h, 1.0 - y))


def parse_thresh(val: Any) -> float | None:
    """Parse optional highlight detection threshold in [0.0, 10.0]."""
    if val is None or str(val).strip() == "":
        return None
    try:
        t = float(val)
    except ValueError:
        raise ValueError("Threshold must be a number (e.g. 2.0)")
    if not (0.0 <= t <= 10.0):
        raise ValueError("Threshold must be between 0 and 10")
    return round(t, 2)


def short(e: BaseException | str) -> str:
    """Return a concise single-line error message."""
    s = str(e).strip()
    return (s.splitlines()[-1][:160]) if s else type(e).__name__


def set_status(name: str, **kw: Any) -> None:
    """Atomically update a streamer's local JSON state file."""
    if not NAME_RE.fullmatch(str(name)):
        raise ValueError("Invalid streamer name")
    p = f"{STATE}/{name}.json"
    d = read_json(p, {})
    d.update(kw, name=name, ts=time.time())
    write_json(p, d)


def terminate_process_tree(proc: subprocess.Popen[Any] | None, timeout: float = 5.0) -> None:
    """Gracefully terminate a process and all its children on both Windows and POSIX."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=timeout)
        else:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.kill()
                proc.wait(timeout=2)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
