"""Whisper transcription with safe NVIDIA CUDA auto-detection and automatic CPU int8 fallback."""
from __future__ import annotations

import ctypes
import inspect
import os
import subprocess
from typing import Any

from .utils import LAST, get_logger, load_audio

logger = get_logger("clipper.transcribe")

_wms: dict[tuple[str, str], Any] = {}
_cuda_cache: dict[str, Any] | None = None


def _check_cuda_dlls() -> tuple[bool, str]:
    """Verify cuBLAS / cuDNN shared libraries are actually loadable before letting CTranslate2 crash."""
    if os.name == "nt":
        candidates = (
            ("cublas64_12.dll", "cublas64_11.dll"),
            ("cudnn_ops64_9.dll", "cudnn_ops_infer64_8.dll", "cudnn64_9.dll", "cudnn64_8.dll"),
        )
    else:
        candidates = (
            ("libcublas.so.12", "libcublas.so.11", "libcublas.so"),
            ("libcudnn_ops.so.9", "libcudnn_ops_infer.so.8", "libcudnn.so.9", "libcudnn.so.8", "libcudnn.so"),
        )
    missing: list[str] = []
    for group in candidates:
        loaded = False
        for lib in group:
            try:
                ctypes.CDLL(lib)
                loaded = True
                break
            except OSError:
                continue
        if not loaded:
            missing.append(group[0])
    if missing:
        return False, f"missing CUDA libraries ({', '.join(missing)})"
    return True, "CUDA libraries loadable"


def detect_cuda_health(force_refresh: bool = False) -> dict[str, Any]:
    """Safely detect whether NVIDIA CUDA is healthy for faster-whisper without crashing on missing DLLs."""
    global _cuda_cache
    if _cuda_cache is not None and not force_refresh:
        return dict(_cuda_cache)

    result: dict[str, Any] = {
        "cuda_available": False,
        "device": "cpu",
        "compute_type": "int8",
        "gpu_name": "",
        "reason": "defaulting to CPU (int8)",
    }

    forced = (os.environ.get("WHISPER_DEVICE") or "auto").strip().lower()
    if forced == "cpu":
        result["reason"] = "WHISPER_DEVICE=cpu explicitly set"
        _cuda_cache = result
        return dict(result)

    # Check GPU presence via ctranslate2 first (lightweight, bundled with faster-whisper)
    cuda_count = 0
    try:
        import ctranslate2  # type: ignore

        if hasattr(ctranslate2, "get_cuda_device_count"):
            cuda_count = int(ctranslate2.get_cuda_device_count())
    except Exception:
        cuda_count = 0

    if cuda_count <= 0:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                cuda_count = torch.cuda.device_count()
                result["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass

    if cuda_count <= 0:
        result["reason"] = "no CUDA-capable GPU detected by CTranslate2"
        _cuda_cache = result
        return dict(result)

    # Try fetching GPU name via nvidia-smi if not yet populated
    if not result["gpu_name"]:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                timeout=4,
            )
            if out.returncode == 0 and out.stdout.strip():
                result["gpu_name"] = out.stdout.decode(errors="replace").splitlines()[0].strip()
        except Exception:
            pass

    dll_ok, dll_msg = _check_cuda_dlls()
    if not dll_ok:
        result["reason"] = f"GPU found ({result['gpu_name'] or 'NVIDIA'}) but {dll_msg}; falling back to CPU int8"
        _cuda_cache = result
        return dict(result)

    result.update(
        cuda_available=True,
        device="cuda",
        compute_type=os.environ.get("WHISPER_COMPUTE_TYPE", "float16"),
        reason=f"NVIDIA CUDA ready ({result['gpu_name'] or 'GPU'})",
    )
    _cuda_cache = result
    return dict(result)


def _load_model(model: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel  # type: ignore

    key = (model, device)
    if key not in _wms:
        _wms[key] = WhisperModel(model, device=device, compute_type=compute_type)
    return _wms[key]


def transcribe(
    path: str,
    lang: str | None = None,
    model: str | None = None,
    prompt: str | None = None,
) -> list[tuple[float, float, str, float]]:
    """Transcribe audio with word timestamps. Automatically falls back from CUDA to CPU int8 on DLL/runtime errors."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        raise RuntimeError("faster-whisper is not installed (pip install faster-whisper)")

    model_name = model or os.environ.get("WHISPER_MODEL") or ("base" if lang == "en" else "small")
    health = detect_cuda_health()
    dev = health["device"]
    ctype = health["compute_type"]

    audio = load_audio(path)

    def _run_on(target_dev: str, target_ctype: str):
        m = _load_model(model_name, target_dev, target_ctype)
        opts: dict[str, Any] = dict(
            language=lang,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=prompt,
        )
        if "hallucination_silence_threshold" in inspect.signature(m.transcribe).parameters:
            opts["hallucination_silence_threshold"] = 2.0
        segs, info = m.transcribe(audio, **opts)
        words = [(w.start, w.end, w.word.strip(), getattr(w, "probability", 1.0)) for s in segs for w in s.words]
        LAST["lang"] = getattr(info, "language", None) or lang
        LAST["whisper_device"] = target_dev
        return words

    if dev == "cuda":
        try:
            return _run_on("cuda", ctype)
        except Exception as e:
            logger.warning("CUDA transcription failed (%s); falling back safely to CPU int8", e)
            # Downgrade cached health so subsequent clips don't hit the same DLL error
            global _cuda_cache
            if _cuda_cache is not None:
                _cuda_cache.update(cuda_available=False, device="cpu", compute_type="int8", reason=f"CUDA fallback: {e}")
            return _run_on("cpu", "int8")

    return _run_on("cpu", "int8")
