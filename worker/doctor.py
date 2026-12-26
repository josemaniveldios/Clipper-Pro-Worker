"""Enhanced `doctor` diagnostic suite verifying FFmpeg, codecs, Streamlink, yt-dlp, IRC, CUDA/CPU, Gemini, and Pillow."""
from __future__ import annotations

import os
import shutil
import socket
import ssl

from .ai_gemini import test_gemini_connectivity
from .render import render, render_emoji_strip_png
from .style import build_hook, parse_context, write_ass
from .transcribe import detect_cuda_health, transcribe
from .utils import ClipError, sh, short


def cmd_doctor(a=None) -> None:
    def report(label: str, status: str, extra: str = "") -> bool:
        badge = {"OK": "OK  ", "SKIP": "SKIP", "WARN": "WARN", "FAIL": "FAIL"}.get(status, status)
        suffix = f" {extra}" if extra else ""
        print(f"[{badge}] {label}{suffix}", flush=True)
        return status in ("OK", "SKIP", "WARN")

    has_ffmpeg = bool(shutil.which("ffmpeg"))
    if not report("ffmpeg installed", "OK" if has_ffmpeg else "FAIL", "" if has_ffmpeg else "-> install ffmpeg, then reopen terminal"):
        return

    enc = sh(["ffmpeg", "-hide_banner", "-encoders"]).stdout.decode(errors="replace")
    flt = sh(["ffmpeg", "-hide_banner", "-filters"]).stdout.decode(errors="replace")
    report("H.264 encoder (libx264)", "OK" if "libx264" in enc else "FAIL")
    report("caption filter (libass)", "OK" if " ass " in flt else "FAIL", "" if " ass " in flt else "-> install a 'full' ffmpeg build")
    report("streamlink (live mode)", "OK" if shutil.which("streamlink") else "FAIL", "" if shutil.which("streamlink") else "-> pip install streamlink")
    report("yt-dlp (VOD URL mode)", "OK" if shutil.which("yt-dlp") else "WARN", "" if shutil.which("yt-dlp") else "-> optional: pip install yt-dlp")

    # Twitch IRC connectivity check
    errs = []
    for port, tls in ((6697, True), (6667, False)):
        try:
            sk = socket.create_connection(("irc.chat.twitch.tv", port), timeout=6)
            if tls:
                sk = ssl.create_default_context().wrap_socket(sk, server_hostname="irc.chat.twitch.tv")
            sk.close()
            report(f"Twitch IRC reachable (port {port})", "OK")
            break
        except (OSError, ssl.SSLError) as e:
            errs.append(f"port {port}: {type(e).__name__}")
    else:
        report("Twitch IRC reachable", "FAIL", f"-> blocked by firewall/network? ({'; '.join(errs)})")

    # Whisper CPU / NVIDIA CUDA health check
    cuda = detect_cuda_health(force_refresh=True)
    if cuda["cuda_available"]:
        report("Whisper acceleration (NVIDIA CUDA)", "OK", f"-> {cuda['reason']}")
    else:
        report("Whisper acceleration (CPU int8 fallback)", "OK", f"-> {cuda['reason']}")

    # Gemini API connectivity (non-fatal SKIP if unset)
    g_status, g_detail = test_gemini_connectivity()
    report("Gemini AI (Google AI Studio)", g_status, f"-> {g_detail}")

    # Pillow + color emoji PNG rendering check
    os.makedirs("doctor_tmp", exist_ok=True)
    emoji_png = render_emoji_strip_png(["🔥", "😱"], "doctor_tmp/emojis.png")
    if emoji_png and os.path.isfile(emoji_png):
        report("Pillow color emoji overlay", "OK", f"-> {emoji_png}")
    else:
        report("Pillow color emoji overlay", "WARN", "-> pip install Pillow for color emoji overlays")

    # Whisper transcription smoke test
    wav, vid = "doctor_tmp/t.wav", "doctor_tmp/t.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=300:d=3", "-ar", "16000", wav])
    try:
        transcribe(wav)
        report("captions (faster-whisper + model download)", "OK")
    except Exception as e:
        report("captions (faster-whisper + model download)", "FAIL", "-> " + short(e))

    # Full vertical 9:16 + facecam + 3-color ASS + emoji overlay render smoke test
    sh([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30:d=4",
        "-f", "lavfi", "-i", "sine=f=440:d=4",
        "-shortest", "-c:v", "libx264", "-c:a", "aac", vid,
    ])
    sample_words = [
        (0.2, 0.7, "esta", 0.9), (0.7, 1.3, "mierda", 0.9), (1.3, 2.0, "destrozó", 0.9),
        (2.1, 2.6, "el", 0.9), (2.6, 3.2, "coche", 0.9), (3.2, 3.8, "brutal", 0.9),
    ]
    ctx = {"game": "GTA 6", "title": "Choque brutal en GTA 6"}
    pctx = parse_context(ctx, "GTA 6, coche")
    hook, ass_hook = build_hook(sample_words, sample_words, ctx, pctx["keywords"], "test", "es", 85)
    write_ass(sample_words, hook, 4, "doctor_tmp/t.ass", keywords=pctx["keywords"], ass_hook=ass_hook)
    try:
        render(vid, 0, 4, "doctor_tmp/out.mp4", (0.0, 0.0, 0.28, 0.28), "doctor_tmp/t.ass", emojis=["🔥", "😱"])
        report("vertical 9:16 render (cam + captions + emojis)", "OK", "-> doctor_tmp/out.mp4 (open it and check)")
    except ClipError as e:
        report("vertical 9:16 render (cam + captions + emojis)", "FAIL", "-> " + short(e))
