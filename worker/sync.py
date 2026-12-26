"""Cloud sync & worker pairing client connecting a local PC/GPU worker to the Vercel dashboard."""
from __future__ import annotations

import json
import os
import platform
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .transcribe import detect_cuda_health
from .utils import STATE, get_logger, read_json

logger = get_logger("clipper.sync")

WORKER_CONFIG_PATH = os.path.join(STATE, "worker_config.json")
WORKER_VERSION = "0.2.0-prealpha"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _validate_api_url(api_url: str) -> str:
    """Enforce HTTPS for remote worker API and signed upload URLs (HTTP allowed only for loopback)."""
    clean = (api_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("API URL must start with https:// (e.g. https://clipper-pro-studio.vercel.app)")
    if parsed.username or parsed.password:
        raise ValueError("API URL must not contain embedded credentials")
    if parsed.scheme == "http" and parsed.hostname.lower() not in _LOCAL_HOSTS:
        raise ValueError("Remote API URLs must use https:// to protect worker Bearer tokens in transit")
    return clean


def load_worker_config() -> dict[str, Any]:
    cfg = read_json(WORKER_CONFIG_PATH, {})
    # Allow environment variables to override stored pairing config (great for Docker)
    if os.environ.get("CLIPPER_API_URL"):
        cfg["api_url"] = os.environ["CLIPPER_API_URL"].rstrip("/")
    if os.environ.get("CLIPPER_WORKER_TOKEN"):
        cfg["token"] = os.environ["CLIPPER_WORKER_TOKEN"]
    if os.environ.get("CLIPPER_WORKER_NAME"):
        cfg["name"] = os.environ["CLIPPER_WORKER_NAME"]
    return cfg


def save_worker_config(cfg: dict[str, Any]) -> None:
    """Atomically persist worker pairing config with restrictive POSIX 0o600 permissions."""
    d = os.path.dirname(WORKER_CONFIG_PATH)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{WORKER_CONFIG_PATH}.{os.getpid()}.{threading.get_ident()}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=None)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, WORKER_CONFIG_PATH)
    if os.name != "nt":
        try:
            os.chmod(WORKER_CONFIG_PATH, 0o600)
        except OSError:
            pass


class CloudSyncClient:
    """HTTP client authenticated with a paired worker bearer token."""

    def __init__(self, api_url: str, token: str, worker_id: str | None = None, name: str | None = None):
        self.api_url = _validate_api_url(api_url)
        self.token = token
        self.worker_id = worker_id or ""
        self.name = name or f"{socket.gethostname()} ({platform.system()})"

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 20.0) -> dict[str, Any]:
        url = f"{self.api_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": f"ClipperProWorker/{WORKER_VERSION}",
        }
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"API {method} {path} failed ({e.code}): {err_body}")

    def pair(self) -> dict[str, Any]:
        cuda = detect_cuda_health()
        res = self._request("POST", "/api/worker/pair", {
            "name": self.name,
            "gpu_enabled": bool(cuda["cuda_available"]),
            "gpu_name": cuda.get("gpu_name", ""),
            "whisper_device": cuda["device"],
            "gemini_enabled": bool(os.environ.get("GEMINI_API_KEY")),
            "version": WORKER_VERSION,
        })
        if res.get("worker_id"):
            self.worker_id = str(res["worker_id"])
        return res

    def heartbeat(self, active_captures: int = 0, channels: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        cuda = detect_cuda_health()
        return self._request("POST", "/api/worker/heartbeat", {
            "worker_id": self.worker_id,
            "name": self.name,
            "gpu_enabled": bool(cuda["cuda_available"]),
            "gpu_name": cuda.get("gpu_name", ""),
            "whisper_device": cuda["device"],
            "active_captures": active_captures,
            "gemini_enabled": bool(os.environ.get("GEMINI_API_KEY")),
            "version": WORKER_VERSION,
            "channels": channels or [],
        })

    def poll_jobs(self) -> list[dict[str, Any]]:
        res = self._request("GET", "/api/worker/jobs")
        return list(res.get("jobs") or [])

    def update_job(self, job_id: str, status: str, result: dict[str, Any] | None = None, error: str | None = None) -> dict[str, Any]:
        return self._request("PATCH", "/api/worker/jobs", {
            "job_id": job_id,
            "status": status,
            "result": result or {},
            "error": error,
        })

    def sync_clip(self, clip_meta: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/worker/clips", clip_meta)

    def upload_file_to_signed_url(self, signed_url: str, local_path: str, content_type: str = "video/mp4") -> bool:
        if not signed_url or not os.path.isfile(local_path):
            return False
        safe_url = _validate_api_url(signed_url)
        with open(local_path, "rb") as f:
            data = f.read()
        req = urllib.request.Request(
            safe_url,
            data=data,
            headers={"Content-Type": content_type},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return 200 <= resp.status < 300


def pair_worker(token: str, api_url: str, name: str | None = None) -> dict[str, Any]:
    """Pair this local machine with the Clipper Pro web dashboard."""
    api_clean = _validate_api_url(api_url)
    if not token or len(token.strip()) < 12:
        raise ValueError("Worker token looks invalid; generate one from Settings -> Worker Pairing")
    client = CloudSyncClient(api_clean, token.strip(), name=name)
    res = client.pair()
    save_worker_config({
        "api_url": api_clean,
        "token": token.strip(),
        "worker_id": client.worker_id,
        "name": client.name,
        "paired_at": time.time(),
    })
    return res
