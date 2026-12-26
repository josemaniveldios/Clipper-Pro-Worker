"""9:16 vertical FFmpeg rendering, Pillow/Twemoji color emoji PNG overlays, and thumbnail extraction."""
from __future__ import annotations

import os
import tempfile
from typing import Iterable

from .utils import ClipError, ffmpeg_escape_path, get_logger, sh

logger = get_logger("clipper.render")

# Twemoji asset directory (bundled or cached local PNGs named by lowercase hex codepoint, e.g. 1f525.png)
TWEMOJI_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "twemoji")

# Crisp color palette for vector/Pillow fallback when Twemoji PNGs or color emoji fonts are not installed
EMOJI_FALLBACK_STYLES: dict[str, tuple[tuple[int, int, int], str]] = {
    "🔥": ((255, 102, 26), "FIRE"),
    "💀": ((225, 225, 240), "DEAD"),
    "😱": ((33, 227, 253), "OMG"),
    "😂": ((252, 228, 2), "LOL"),
    "😭": ((56, 189, 248), "CRY"),
    "😤": ((251, 64, 178), "RAGE"),
    "🤯": ((251, 64, 178), "MIND"),
    "👀": ((252, 228, 2), "LOOK"),
    "⚡": ((252, 228, 2), "ZAP"),
    "🏆": ((252, 211, 77), "WIN"),
}


def emoji_to_codepoint(emoji: str) -> str:
    """Convert an emoji string to Twemoji hex filename stem (e.g. '🔥' -> '1f525')."""
    cps = [f"{ord(ch):x}" for ch in emoji.strip() if ord(ch) != 0xFE0F]
    return "-".join(cps)


def render_emoji_strip_png(emojis: Iterable[str], out_path: str, size: int = 72, gap: int = 16) -> str | None:
    """Render up to 2 color emojis onto a transparent PNG for FFmpeg overlay compositing.

    Resolution order:
      1. Bundled/cached Twemoji PNG in `apps/worker/assets/twemoji/<codepoint>.png`.
      2. System color emoji font via Pillow (`Segoe UI Emoji`, `Noto Color Emoji`, `Apple Color Emoji`).
      3. High-contrast styled Pillow circular emoji badge fallback (never crashes).
    """
    items = [str(e).strip() for e in emojis if str(e).strip()][:2]
    if not items:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        logger.debug("Pillow not installed; skipping color emoji PNG overlay")
        return None

    width = len(items) * size + max(0, len(items) - 1) * gap + 12
    height = size + 12
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    # Try locating a color emoji font once
    emoji_font = None
    font_candidates = [
        "C:/Windows/Fonts/seguiemj.ttf",
        "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        "/System/Library/Fonts/Apple Color Emoji.ttc",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                emoji_font = ImageFont.truetype(fp, int(size * 0.78))
                break
            except Exception:
                continue

    for idx, em in enumerate(items):
        x0 = 6 + idx * (size + gap)
        y0 = 6
        cp = emoji_to_codepoint(em)
        twemoji_path = os.path.join(TWEMOJI_DIR, f"{cp}.png")
        if os.path.isfile(twemoji_path):
            try:
                icon = Image.open(twemoji_path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
                canvas.alpha_composite(icon, (x0, y0))
                continue
            except Exception:
                pass

        if emoji_font is not None:
            try:
                draw = ImageDraw.Draw(canvas)
                draw.text((x0 + size // 2, y0 + size // 2), em, font=emoji_font, anchor="mm", embedded_color=True)
                continue
            except Exception:
                pass

        # Crisp vector badge fallback with bold drop shadow so overlay always renders cleanly on headless Linux
        draw = ImageDraw.Draw(canvas)
        rgb, label = EMOJI_FALLBACK_STYLES.get(em, ((251, 64, 178), "!"))
        # Shadow
        draw.ellipse((x0 + 3, y0 + 4, x0 + size + 3, y0 + size + 4), fill=(0, 0, 0, 150))
        # Outer dark border + vibrant fill
        draw.ellipse((x0, y0, x0 + size, y0 + size), fill=(20, 18, 26, 235), outline=(rgb[0], rgb[1], rgb[2], 255), width=4)
        # Inner accent highlight
        draw.ellipse((x0 + 8, y0 + 8, x0 + size - 8, y0 + size - 8), fill=(rgb[0], rgb[1], rgb[2], 220))
        try:
            badge_font = ImageFont.load_default()
            draw.text((x0 + size // 2, y0 + size // 2), label[:4], fill=(16, 14, 22, 255), font=badge_font, anchor="mm")
        except Exception:
            pass

    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def render(
    src: str,
    t0: float,
    t1: float,
    out: str,
    cam: tuple[float, float, float, float] | None = None,
    ass: str | None = None,
    emojis: Iterable[str] | None = None,
) -> None:
    """9:16 (1080x1920). With cam: facecam on top (~39%, 756px), gameplay below (~61%, 1164px). Else blurred bg."""
    emoji_png: str | None = None
    tmp_emoji_dir: str | None = None
    try:
        if emojis:
            tmp_emoji_dir = tempfile.mkdtemp(prefix="clipper_em_")
            emoji_png = render_emoji_strip_png(emojis, os.path.join(tmp_emoji_dir, "emojis.png"))

        if cam:
            x, y, w, h = cam
            fc = (
                f"[0:v]split=2[g][c];"
                f"[c]crop=iw*{w}:ih*{h}:iw*{x}:ih*{y},scale=1080:756:force_original_aspect_ratio=increase,crop=1080:756[cam];"
                f"[g]scale=1080:1164:force_original_aspect_ratio=increase,crop=1080:1164[game];"
                f"[cam][game]vstack[v]"
            )
        else:
            fc = (
                "[0:v]split=2[a][b];"
                "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
                "[b]scale=1080:-2[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
            )

        cur_label = "[v]"
        if ass:
            fc += f";{cur_label}ass=filename={ffmpeg_escape_path(ass)}[v_ass]"
            cur_label = "[v_ass]"

        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}", "-i", src]
        if emoji_png and os.path.isfile(emoji_png):
            cmd += ["-i", emoji_png]
            # Position color emoji badge cleanly near the hook seam (centered horizontally, y=774)
            fc += f";{cur_label}[1:v]overlay=(W-w)/2:774:format=auto[v_em]"
            cur_label = "[v_em]"

        cmd += [
            "-t", f"{max(0.2, t1 - t0):.2f}",
            "-filter_complex", fc,
            "-map", cur_label,
            "-map", "0:a?",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "21",
            "-c:a", "aac",
            "-b:a", "160k",
            "-movflags", "+faststart",
            out,
        ]
        sh(cmd)
    finally:
        if tmp_emoji_dir:
            try:
                import shutil
                shutil.rmtree(tmp_emoji_dir, ignore_errors=True)
            except Exception:
                pass


def generate_thumbnail(video_path: str, out_path: str, at_sec: float = 1.0) -> str | None:
    """Extract a crisp JPEG thumbnail from a rendered clip."""
    try:
        d = os.path.dirname(out_path)
        if d:
            os.makedirs(d, exist_ok=True)
        sh([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, at_sec):.2f}",
            "-i", video_path,
            "-frames:v", "1",
            "-q:v", "3",
            out_path,
        ])
        return out_path if os.path.isfile(out_path) else None
    except ClipError:
        return None
