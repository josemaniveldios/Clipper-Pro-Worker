"""Live stream capture, VOD clipping, local :8000 dashboard server, and cloud worker loop."""
from __future__ import annotations

import base64
import glob
import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from typing import Any

from .ai_gemini import apply_gemini_fixes, llm_hooks, polish_clip_with_gemini
from .chat import Chat, load_chat_log
from .detect import find_moments
from .render import generate_thumbnail, render
from .style import (
    apply_local_replacements,
    censor_word,
    clean,
    hashtags,
    hook_candidates,
    moment_signals,
    parse_context,
    style_hook,
    write_ass,
)
from .sync import CloudSyncClient, load_worker_config, pair_worker
from .transcribe import transcribe
from .utils import (
    LAST,
    NAME_RE,
    OUT,
    STATE,
    THUMBS,
    WIDE,
    WIN,
    ClipError,
    cam_arg,
    duration,
    get_logger,
    norm_url,
    parse_thresh,
    read_json,
    safe_tag,
    set_status,
    sh,
    short,
    slug,
    terminate_process_tree,
    validate_public_url,
    write_json,
)

logger = get_logger("clipper.capture")
WATCHERS: dict[str, subprocess.Popen[Any]] = {}


def _cli_entrypoint() -> list[str]:
    """Return command prefix to spawn child watcher processes cleanly."""
    root_script = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "clipper.py"))
    if os.path.isfile(root_script):
        return [sys.executable, root_script]
    return [sys.executable, "-m", "worker.cli"]


def stream_meta(url: str) -> dict[str, str]:
    """Title/game of the live stream via streamlink (no API key needed). {} on failure."""
    try:
        safe_url = validate_public_url(url)
        r = subprocess.run(["streamlink", "--json", "--", safe_url], capture_output=True, timeout=30)
        m = json.loads(r.stdout.decode(errors="replace")).get("metadata") or {}
        return {"title": m.get("title") or "", "game": m.get("category") or "", "author": m.get("author") or ""}
    except Exception:
        return {}


def stream_check(url: str) -> tuple[bool, str]:
    """(is_live, reason). streamlink exits non-zero both when offline and when broken; last message says which."""
    try:
        safe_url = validate_public_url(url)
        r = subprocess.run(["streamlink", "--stream-url", "--", safe_url, "best"], capture_output=True, timeout=60)
    except ValueError as e:
        return False, str(e)
    except subprocess.TimeoutExpired:
        return False, "streamlink timed out (network slow or blocked?)"
    if r.returncode == 0:
        return True, ""
    msg = (r.stderr + r.stdout).decode(errors="replace").strip().splitlines()
    return False, (msg[-1].strip()[:200] if msg else f"streamlink exit code {r.returncode}")


def snapshot_stream(url: str) -> str:
    """Grab a single JPEG frame from a live stream (or active buffer) for the visual Facecam picker."""
    safe_url = validate_public_url(url)
    name = slug(safe_url)
    segs = sorted(glob.glob(f"buf/{name}/s_*.ts"))
    src = None
    if segs:
        src = segs[-1]
    else:
        if not shutil.which("streamlink"):
            raise ValueError("streamlink not installed; upload a screenshot image instead")
        r = subprocess.run(["streamlink", "--stream-url", "--", safe_url, "best"], capture_output=True, timeout=20)
        if r.returncode != 0 or not r.stdout.strip():
            raise ValueError("Stream appears offline (or unreachable). You can upload a screenshot instead.")
        src = r.stdout.decode(errors="replace").strip().splitlines()[0]
    r2 = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", src, "-frames:v", "1", "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
        capture_output=True,
        timeout=25,
    )
    if r2.returncode != 0 or not r2.stdout:
        raise ValueError("Could not capture frame from stream. You can upload a screenshot instead.")
    return "data:image/jpeg;base64," + base64.b64encode(r2.stdout).decode("ascii")


def make_clip(
    src: str,
    t: float,
    score: int,
    cam: tuple[float, float, float, float] | None,
    tag: str,
    lead: float = 14,
    tail: float = 8,
    wall: float | None = None,
    lang: str | None = None,
    model: str | None = None,
    ctx: dict[str, Any] | None = None,
    glossary: str | None = None,
    theme: str = "reference_3color",
    censor_enabled: bool = True,
    sync_client: CloudSyncClient | None = None,
) -> dict[str, Any]:
    os.makedirs(WIDE, exist_ok=True)
    os.makedirs(THUMBS, exist_ok=True)
    d = duration(src)
    t0, t1 = max(0.0, t - lead), min(d, t + tail)
    file_tag = safe_tag(tag)
    name = f"{file_tag}_{time.strftime('%m%d_%H%M%S')}_{int(t):05d}"
    base, wide = f"{OUT}/{name}", f"{WIDE}/{name}.mp4"
    # Re-encode the cut so the clip starts cleanly on a keyframe with zero freeze.
    sh([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}", "-i", src, "-t", f"{t1 - t0:.2f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-c:a", "aac", "-movflags", "+faststart", wide,
    ])
    ctx = ctx or {}
    parsed_ctx = parse_context(ctx, glossary)
    notes: list[str] = []
    try:
        words = transcribe(wide, lang, model, parsed_ctx["prompt"])
    except Exception as e:
        words = []
        notes.append("no captions: " + short(e))
        print("  captions failed:", short(e), flush=True)

    lg = lang or LAST.get("lang")
    words = apply_local_replacements(words, parsed_ctx["replacements"])
    near = [w for w in words if w[0] >= (t - t0) - 6]

    # Try Gemini AI polish (with free-tier quota guard & 100% graceful local fallback)
    polish = polish_clip_with_gemini(
        words=words,
        near_words=near,
        ctx=ctx,
        keywords=parsed_ctx["keywords"],
        glossary=glossary,
        tag=tag,
        lg=lg,
        score=score,
        seed=name,
        censor_enabled=censor_enabled,
    )
    if polish.get("fixes"):
        words = apply_gemini_fixes(words, polish["fixes"])

    # Preserve legacy Anthropic hook option if user set ANTHROPIC_API_KEY and not GEMINI_API_KEY
    ai_mode = polish.get("ai_mode", "local")
    options = list(polish.get("hook_options") or [])
    if ai_mode == "local" and os.environ.get("ANTHROPIC_API_KEY"):
        sig = moment_signals(words, near, parsed_ctx["keywords"], ctx, tag)
        ai_h = llm_hooks(near or words, ctx, glossary, tag, lg)
        if ai_h:
            options = list(dict.fromkeys(ai_h + hook_candidates(sig, ctx, tag, lg, name)))[:4]
            ai_mode = "anthropic"

    hook_text = polish["hook"] if ai_mode.startswith("gemini") else (options[0] if options else polish["hook"])
    hook_keyword = polish.get("hook_keyword") or ""
    yellow_words = list(polish.get("yellow_words") or [])
    emojis = list(polish.get("emojis") or [])

    prof = any(censor_word(w[2])[1] for w in words)
    hook, ass_hook = style_hook(
        hook_text.split(),
        ctx,
        parsed_ctx["keywords"],
        lg,
        score,
        prof,
        hook_keyword=hook_keyword,
        emojis_override=emojis,
        theme=theme,
        censor_enabled=censor_enabled,
    )
    tags = hashtags(tag, ctx.get("game"), lg, parsed_ctx["keywords"], extra_tags=polish.get("tags"))
    caption_body = polish.get("caption") or hook
    caption = f"{caption_body}\n{tags}".strip()

    ass = None
    if words or hook:
        ass = base + ".ass"
        write_ass(
            words,
            hook,
            t1 - t0,
            ass,
            keywords=parsed_ctx["keywords"],
            ass_hook=ass_hook,
            yellow_words=yellow_words,
            theme=theme,
            censor_enabled=censor_enabled,
        )

    out = base + ".mp4"
    # Step-by-step fallback so a vertical clip always exists: cam+captions+emojis -> cam+captions -> captions -> plain
    attempts = [(cam, ass, emojis), (cam, ass, None)]
    if cam:
        attempts.append((None, ass, None))
    attempts.append((None, None, None))

    for c, s, em in attempts:
        try:
            render(wide, 0, t1 - t0, out, c, s, emojis=em)
            break
        except ClipError as e:
            notes.append("render fallback: " + short(e))
            print("  render fallback:", short(e), flush=True)
    else:
        raise ClipError("render failed: " + " | ".join(notes))

    thumb_rel = None
    thumb_path = f"{THUMBS}/{name}.jpg"
    if generate_thumbnail(out, thumb_path, at_sec=min(1.5, max(0.2, (t1 - t0) * 0.25))):
        thumb_rel = f"thumbs/{name}.jpg"

    meta = {
        "file": name + ".mp4",
        "wide": f"wide/{name}.mp4",
        "thumb": thumb_rel,
        "score": score,
        "channel": tag,
        "at": int(t),
        "hook": hook,
        "hook_text": hook_text,
        "hook_keyword": hook_keyword,
        "hook_options": options,
        "hook_src": "ai" if ai_mode != "local" else "local",
        "ai_mode": ai_mode,
        "yellow_words": yellow_words,
        "emojis": emojis,
        "caption_theme": theme,
        "caption": caption,
        "tags": tags,
        "hashtags": [t_item.lstrip("#") for t_item in tags.split() if t_item.startswith("#")],
        "words": [[round(float(w[0]), 2), round(float(w[1]), 2), w[2]] for w in words],
        "keywords": sorted(parsed_ctx["keywords"]),
        "cam": list(cam) if cam else None,
        "rctx": {"game": ctx.get("game"), "title": ctx.get("title")},
        "clip_len": round(t1 - t0, 2),
        "rev": 0,
        "lang": lg,
        "notes": notes,
        "delay": int(time.time() - wall) if wall else None,
        "dur": round(t1 - t0),
        "made": time.time(),
    }
    write_json(base + ".json", meta)
    print(f"  clip: {out}  score={score}  ai={ai_mode}  hook={hook!r}" + (f"  WARN: {notes}" if notes else ""), flush=True)

    if sync_client is not None:
        try:
            sync_res = sync_client.sync_clip(meta)
            uploads = sync_res.get("uploads") or {}
            if uploads.get("vertical_upload_url"):
                sync_client.upload_file_to_signed_url(uploads["vertical_upload_url"], out, "video/mp4")
            if uploads.get("wide_upload_url"):
                sync_client.upload_file_to_signed_url(uploads["wide_upload_url"], wide, "video/mp4")
            if uploads.get("thumbnail_upload_url") and os.path.isfile(thumb_path):
                sync_client.upload_file_to_signed_url(uploads["thumbnail_upload_url"], thumb_path, "image/jpeg")
        except Exception as e:
            logger.warning("Cloud clip sync failed (local clip saved safely): %s", e)

    return meta


def rehook(
    file: str,
    text: str,
    hook_keyword: str | None = None,
    yellow_words: list[str] | None = None,
    theme: str = "reference_3color",
    emojis: list[str] | None = None,
    trim_start: float | None = None,
    trim_end: float | None = None,
) -> dict[str, Any]:
    """Re-render an existing clip with updated hook, keyword, yellow words, theme, or trim window."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.mp4", str(file)) or ".." in str(file):
        raise ValueError("Invalid clip name")
    base = f"{OUT}/{file[:-4]}"
    m = read_json(base + ".json", None)
    if not m or "words" not in m:
        raise ValueError("This clip was made by an older version and can't be edited")
    text = clean(" ".join(str(text or "").split()))[:100]
    if not text:
        raise ValueError("Hook is empty")

    kws = set(m.get("keywords") or [])
    words = [tuple(w) for w in m["words"]]
    t_start = max(0.0, float(trim_start)) if trim_start is not None else 0.0
    t_end = min(float(m["clip_len"]), float(trim_end)) if trim_end is not None else float(m["clip_len"])
    if t_end <= t_start + 0.5:
        t_start, t_end = 0.0, float(m["clip_len"])

    # Shift word timestamps when trimming
    trimmed_words = [
        (max(0.0, float(w[0]) - t_start), max(0.05, float(w[1]) - t_start), w[2])
        for w in words
        if float(w[1]) > t_start and float(w[0]) < t_end
    ]
    prof = any(censor_word(w[2])[1] for w in trimmed_words)
    use_emojis = emojis if emojis is not None else m.get("emojis")
    use_yw = yellow_words if yellow_words is not None else m.get("yellow_words")
    use_hk = hook_keyword if hook_keyword is not None else m.get("hook_keyword")

    plain, ass_hook = style_hook(
        text.split(),
        m.get("rctx") or {},
        kws,
        m.get("lang"),
        m.get("score", 0),
        prof,
        hook_keyword=use_hk,
        emojis_override=use_emojis,
        theme=theme,
    )
    new_dur = round(t_end - t_start, 2)
    write_ass(trimmed_words, plain, new_dur, base + ".ass", keywords=kws, ass_hook=ass_hook, yellow_words=use_yw, theme=theme)
    tmp = f"{WIDE}/{file[:-4]}.rehook.mp4"
    out_root = os.path.realpath(OUT)
    wide_path = os.path.realpath(os.path.join(OUT, str(m["wide"])))
    if os.path.commonpath([out_root, wide_path]) != out_root or not os.path.isfile(wide_path):
        raise ValueError("Invalid wide clip path")
    render(wide_path, t_start, t_end, tmp, tuple(m["cam"]) if m.get("cam") else None, base + ".ass", emojis=use_emojis)
    os.replace(tmp, base + ".mp4")
    m.update(
        hook=plain,
        hook_text=text,
        hook_keyword=use_hk or "",
        yellow_words=use_yw or [],
        caption_theme=theme,
        emojis=use_emojis or [],
        caption=f"{plain}\n{m.get('tags', '')}".strip(),
        dur=round(new_dur),
        rev=int(m.get("rev", 0)) + 1,
    )
    write_json(base + ".json", m)
    return m


def cmd_clip(a) -> None:
    src = a.src
    if not src.startswith("http") and not os.path.exists(src):
        vids = [f for f in os.listdir(".") if f.lower().endswith((".mp4", ".mkv", ".webm", ".mov", ".ts"))]
        sys.exit(f"File not found: {src!r}\nVideo files in this folder: {vids or 'none'}")
    if src.startswith("http"):
        safe_src = validate_public_url(src)
        sh(["yt-dlp", "-f", "best[height<=720]/best", "-o", "vod.%(ext)s", "--force-overwrites", "--", safe_src])
        vods = glob.glob("vod.*")
        if not vods:
            sys.exit("yt-dlp did not produce a video file")
        src = vods[0]
    chat = load_chat_log(a.chat_log, int(duration(src) / WIN) + 1) if a.chat_log else None
    ms = find_moments(
        src,
        max_n=a.max,
        chat=chat,
        wc=a.chat_weight,
        thresh=a.thresh if a.thresh is not None else (2.0 if chat is not None else 2.5),
    )
    print(f"{len(ms)} moments found")
    if not ms:
        print(f"  audio: {LAST['windows'] * WIN:.0f}s analyzed. Strongest peak scored {LAST['maxz']:.2f} (needs >= threshold, default 2.5).")
        print(f"  Try:  python clipper.py clip \"{a.src}\" --max {a.max} --thresh {max(0.5, LAST['maxz'] * 0.8):.1f}")
    for t, s in ms:
        make_clip(src, t, s, a.cam, os.path.splitext(os.path.basename(src))[0], lang=a.lang, model=a.model, glossary=a.context)


def process_segment(a, name: str, seg: str, cur: str, prev: str | None, chat: Chat | None, cnt: dict[str, Any]) -> None:
    first = prev or cur
    wall0 = os.path.getmtime(first) - duration(first)
    if prev:
        joined = f"{seg}/join.mkv"
        fp = lambda p: os.path.abspath(p).replace("\\", "/")
        with open(f"{seg}/l.txt", "w", encoding="utf-8") as f:
            f.write(f"file '{fp(prev)}'\nfile '{fp(cur)}'\n")
        sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", f"{seg}/l.txt", "-c", "copy", joined])
        lead = duration(prev)
    else:
        joined, lead = cur, 0.0
    cc = chat.counts(wall0, int(duration(joined) / WIN) + 1, a.chat_lag) if chat else None
    th = a.thresh if a.thresh is not None else (2.0 if chat else 2.5)
    for t, s in find_moments(joined, start=lead, max_n=1, chat=cc, wc=a.chat_weight, thresh=th):
        today = time.strftime("%Y-%m-%d")
        if cnt.get("day") != today:
            cnt.update(day=today, n=0)
        if cnt["n"] < a.per_day:
            make_clip(
                joined, t, s, a.cam, name,
                wall=wall0 + t, lang=a.lang, model=a.model,
                ctx=cnt.get("meta"), glossary=a.context,
                sync_client=cnt.get("sync_client"),
            )
            cnt["n"] += 1
            set_status(name, clips=cnt["n"], last_clip=time.time(), audio_peak=round(float(LAST.get("maxz", 0.0)), 2))


def refresh_meta_async(url: str, name: str, cnt: dict[str, Any]) -> None:
    """Fetch stream title/game in a background thread so run_live never stalls for 30s."""
    if cnt.get("meta_busy"):
        return
    cnt["meta_busy"] = True

    def _worker():
        try:
            meta = stream_meta(url)
            if meta:
                cnt["meta"] = meta
                set_status(name, game=meta.get("game", ""), title=meta.get("title", ""))
        finally:
            cnt["meta_t"] = time.time()
            cnt["meta_busy"] = False

    threading.Thread(target=_worker, daemon=True).start()


def run_live(a, name: str, seg: str, chat: Chat | None, cnt: dict[str, Any]) -> None:
    shutil.rmtree(seg, ignore_errors=True)
    os.makedirs(seg)
    safe_src = validate_public_url(a.src)
    p1 = subprocess.Popen(["streamlink", "--stdout", "--", safe_src, "best"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p2 = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", "-", "-c", "copy", "-f", "segment", "-segment_time", str(a.seg),
         "-reset_timestamps", "1", f"{seg}/s_%05d.ts"],
        stdin=p1.stdout,
    )
    if p1.stdout:
        p1.stdout.close()
    done, prev = 0, None
    try:
        while True:
            if time.time() - cnt.get("meta_t", 0) > 300:
                refresh_meta_async(a.src, name, cnt)
            segs = sorted(glob.glob(f"{seg}/s_*.ts"))
            ended = p2.poll() is not None
            ready = len(segs) - (0 if ended else 1)
            while ready > done:
                cur = segs[done]
                done += 1
                try:
                    process_segment(a, name, seg, cur, prev, chat, cnt)
                except Exception as e:
                    print("segment error:", e, flush=True)
                if prev and os.path.exists(prev):
                    try:
                        os.remove(prev)
                    except OSError:
                        pass
                prev = cur
            if chat:
                now = time.time()
                set_status(
                    name,
                    chat_ok=chat.ok,
                    chat_err=chat.err,
                    chat_total=len(chat.t),
                    chat_10s=chat.velocity_10s(now),
                    hype_10s=chat.hype_10s(now),
                )
            if ended and done >= ready:
                break
            time.sleep(3)
    finally:
        for proc in (p1, p2):
            terminate_process_tree(proc)


def cmd_watch(a) -> None:
    if not shutil.which("streamlink"):
        sys.exit("streamlink not found: pip install streamlink")
    a.src = norm_url(a.src)
    name = slug(a.src)
    seg = f"buf/{name}"
    chat = Chat(name) if a.chat else None
    cfg = load_worker_config()
    sync_client = CloudSyncClient(cfg["api_url"], cfg["token"], cfg.get("worker_id"), cfg.get("name")) if cfg.get("api_url") and cfg.get("token") else None
    cnt: dict[str, Any] = {"sync_client": sync_client}
    print(f"watching {a.src}; starts recording when the stream goes live. Ctrl-C to stop.", flush=True)
    last = None
    while True:
        live, reason = stream_check(a.src)
        if not live:
            if reason != last:
                print(f"not recording: {reason}", flush=True)
                last = reason
            set_status(name, state="offline", url=a.src, reason=reason)
            time.sleep(30)
            continue
        last = None
        print("stream is live, recording", flush=True)
        set_status(name, state="live", live_since=time.time(), reason="")
        try:
            run_live(a, name, seg, chat, cnt)
        except Exception as e:
            print("error:", e, flush=True)
        print("stream ended", flush=True)
        time.sleep(30)


def spawn(url: str, cam: str | None, chat: bool, lang: str | None = None, context: str | None = None, thresh: Any = None) -> str:
    url = norm_url(url)
    if cam:
        cam_arg(cam)
    th = parse_thresh(thresh)
    context = (context or "").strip()[:300]
    lang = (lang or "").strip().lower()
    lang = "" if lang == "auto" else lang
    if lang and not (lang.isalpha() and len(lang) <= 3):
        raise ValueError("bad language code")
    name = slug(url)
    if name in WATCHERS and WATCHERS[name].poll() is None:
        stop(name)
        time.sleep(1)
    use_chat = bool(chat) and "twitch.tv" in url
    cmd = (
        _cli_entrypoint()
        + ["watch", url]
        + (["--cam", cam] if cam else [])
        + (["--chat"] if use_chat else [])
        + (["--lang", lang] if lang else [])
        + ([f"--context={context}"] if context else [])
        + (["--thresh", str(th)] if th is not None else [])
    )
    os.makedirs(STATE, exist_ok=True)
    with open(f"{STATE}/{name}.log", "w", encoding="utf-8") as logf:
        WATCHERS[name] = subprocess.Popen(
            cmd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name != "nt"),
        )
    set_status(
        name,
        state="connecting",
        url=url,
        cam=cam or "",
        lang=lang,
        context=context,
        thresh=th,
        chat=use_chat,
        clips=0,
        chat_ok=False,
        chat_10s=0,
    )
    return name


def stop(name: str, write_state: bool = True) -> None:
    p = WATCHERS.get(name)
    terminate_process_tree(p)
    if write_state:
        set_status(name, state="stopped")


def remove_streamer(name: str) -> None:
    if not name or not re.fullmatch(r"[A-Za-z0-9_-]+", str(name)):
        raise ValueError("Invalid streamer name")
    stop(name, write_state=False)
    WATCHERS.pop(name, None)
    for ext in (".json", ".log"):
        fp = f"{STATE}/{name}{ext}"
        if os.path.exists(fp):
            try:
                os.remove(fp)
            except OSError:
                pass


def state() -> dict[str, Any]:
    st = []
    for f in glob.glob(f"{STATE}/*.json"):
        if os.path.basename(f) in ("worker_config.json", "gemini_quota.json"):
            continue
        try:
            d = read_json(f)
            if not d or "name" not in d:
                continue
            p = WATCHERS.get(d["name"])
            d["alive"] = bool(p and p.poll() is None)
            if not d["alive"]:
                d["state"] = "stopped"
            log_path = f"{STATE}/{d['name']}.log"
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
                    d["log"] = lf.read()[-160:]
            else:
                d["log"] = ""
            st.append(d)
        except Exception:
            pass
    clips = []
    for f in glob.glob(f"{OUT}/*.mp4"):
        if f.endswith("_wide.mp4"):
            continue
        m = read_json(f[:-4] + ".json", None)
        if m:
            clips.append(m)
        elif time.time() - os.path.getmtime(f) > 120:
            nm = os.path.basename(f)
            clips.append({
                "file": nm,
                "wide": None,
                "channel": nm.split("_")[0],
                "score": 0,
                "hook": "",
                "caption": "",
                "notes": ["no metadata"],
                "made": os.path.getmtime(f),
            })
    for d in st:
        d["clips"] = sum(1 for c in clips if c.get("channel") == d["name"])
    return {"streamers": sorted(st, key=lambda d: d["name"]), "clips": sorted(clips, key=lambda m: -m["made"])[:60]}


PAGE = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Clipper Pro — Local Dashboard</title>
<style>
:root{color-scheme:dark light;--bg:#14121a;--card:#1e1b27;--fg:#eee;--mut:#9a95a8;--ac:#fb40b2;--ln:#2d2938;--bad:#e74c3c}
@media(prefers-color-scheme:light){:root{--bg:#f6f3fa;--card:#fff;--fg:#1d1930;--mut:#6d6783;--ln:#e4dff0}}
body{margin:0;font:14px system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1200px;margin:0 auto;padding:20px}h1{font-size:20px;margin:0 0 14px}h2{font-size:13px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em;margin:22px 0 8px}
.box{background:var(--card);border:1px solid var(--ln);border-radius:10px;padding:12px}.add{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input[type=text],input[type=number]{flex:1;min-width:180px;padding:8px 10px;border-radius:8px;border:1px solid var(--ln);background:var(--bg);color:var(--fg)}
input.cam{flex:0 0 175px;min-width:140px}input.th{flex:0 0 110px;min-width:95px}
select{padding:8px;border-radius:8px;border:1px solid var(--ln);background:var(--bg);color:var(--fg)}
button,.btn{padding:8px 12px;border-radius:8px;border:1px solid var(--ln);background:var(--card);color:var(--fg);cursor:pointer;text-decoration:none;font:inherit}
button.p,.btn.p{background:var(--ac);border-color:var(--ac);color:#fff}button.d{color:var(--bad);border-color:var(--ln)}.m{color:var(--mut);font-size:12px}
.row{display:flex;gap:8px;align-items:center;padding:8px 0;border-top:1px solid var(--ln)}.row:first-child{border-top:0}.row .g{flex:1;min-width:0}
.dot{width:10px;height:10px;border-radius:50%;background:#777;flex:none}.dot.live{background:#2ecc71}.dot.offline,.dot.connecting{background:#e6b422}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}.card{background:var(--card);border:1px solid var(--ln);border-radius:10px;overflow:hidden}
.card video{width:100%;aspect-ratio:9/16;background:#000;display:block}.b{padding:10px;display:grid;gap:8px}
textarea{width:100%;box-sizing:border-box;height:62px;resize:none;border-radius:8px;border:1px solid var(--ln);background:var(--bg);color:var(--fg);padding:6px;font:inherit}
.hk{display:grid;gap:5px}.ch{display:flex;flex-wrap:wrap;gap:4px}.chip{padding:4px 8px;font-size:11px;border-radius:999px}.hin{width:100%;box-sizing:border-box}
.r{display:flex;gap:6px;flex-wrap:wrap}.r>*{padding:6px 9px;font-size:12px}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.78);display:none;align-items:center;justify-content:center;padding:16px;z-index:50}
.modal.open{display:flex}.mbox{background:var(--card);border:1px solid var(--ln);border-radius:12px;max-width:860px;width:100%;padding:14px;display:grid;gap:10px}
.cwrap{position:relative;background:#000;border-radius:8px;overflow:hidden;display:flex;justify-content:center;min-height:220px;max-height:60vh}
#FC{max-width:100%;max-height:60vh;cursor:crosshair;display:block}
</style>
<main><h1>Clipper Pro (Local)</h1>
<div class=box><div class=add>
<input type=text id=U placeholder="Channel URL, e.g. https://twitch.tv/hasanabi">
<input type=text class=cam id=C placeholder="Facecam x,y,w,h">
<button type=button onclick=openPicker() title="Draw facecam box on live frame or screenshot">Pick Cam</button>
<select id=L><option value="">Language: auto</option><option value=en>English</option><option value=es>Spanish</option><option value=pt>Portuguese</option><option value=fr>French</option></select>
<input type=number class=th id=T step=0.1 min=0 max=10 placeholder="Thresh (auto)">
<input type=text id=X placeholder="Context: GTA 6, DjMaRiiO, de mario=DjMaRiiO">
<label class=m><input type=checkbox id=K checked> use chat (Twitch)</label>
<button class=p onclick=add()>Watch</button>
</div>
<div class=m style="margin-top:6px">Starts recording automatically when live. Use <b>Pick Cam</b> to draw the facecam box. <b>Thresh</b> controls sensitivity (lower = more clips, default 2.0 with chat / 2.5 without). <b>Context</b> accepts keywords and direct fixes (wrong=right).</div></div>
<h2>Streamers</h2><div class=box id=SL></div><h2>Clips</h2><div class=grid id=CL></div></main>

<div class=modal id=M onclick="if(event.target===this)closePicker()">
<div class=mbox>
<div class=r style="justify-content:space-between;align-items:center"><b>Visual Facecam Picker</b><button onclick=closePicker()>Close</button></div>
<div class=r style="align-items:center">
<button class=p onclick=grabLive()>Grab Live Frame</button>
<label class=btn>Upload Screenshot<input type=file id=FI accept="image/*" style="display:none" onchange=loadImgFile(this)></label>
<button onclick="setPreset(0,0,0.28,0.28)">Top-Left</button>
<button onclick="setPreset(0.72,0,0.28,0.28)">Top-Right</button>
<button onclick="setPreset(0,0.70,0.28,0.30)">Bottom-Left</button>
<button onclick="setPreset(0.72,0.70,0.28,0.30)">Bottom-Right</button>
<button onclick="setPreset(null)">Clear</button>
</div>
<div class=m id=PM>Drag a rectangle over the streamer's facecam.</div>
<div class=cwrap><canvas id=FC width=640 height=360></canvas></div>
<div class=r style="justify-content:space-between;align-items:center">
<span class=m>Selected: <b id=PV>none</b></span>
<button class=p onclick=applyCam()>Apply Coordinates</button>
</div>
</div></div>

<script>
const $=i=>document.getElementById(i);let last="",S={};
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function api(p,b){return (await fetch(p,{method:"POST",body:JSON.stringify(b)})).json()}
async function add(){const url=$("U").value.trim();if(!url)return;const r=await api("/api/watch",{url,cam:$("C").value.trim(),chat:$("K").checked,lang:$("L").value,context:$("X").value.trim(),thresh:$("T").value.trim()});if(r.error)alert(r.error);else{$("U").value="";poll()}}
async function toggle(n){const s=S[n];if(s.alive)await api("/api/stop",{name:n});else await api("/api/watch",{url:s.url,cam:s.cam,chat:s.chat,lang:s.lang||"",context:s.context||"",thresh:s.thresh??""});poll()}
function edit(n){const s=S[n];if(!s)return;$("U").value=s.url||"";$("C").value=s.cam||"";$("L").value=s.lang||"";$("X").value=s.context||"";$("T").value=s.thresh??"";$("K").checked=!!s.chat;$("U").focus();window.scrollTo({top:0,behavior:"smooth"})}
async function del(n){if(!confirm("Remove "+n+" from the list? (Saved clips are kept.)"))return;await api("/api/remove",{name:n});poll()}
function useHook(b){b.closest(".b").querySelector(".hin").value=b.dataset.v}
async function applyHook(b){const v=b.closest(".b").querySelector(".hin").value.trim();b.textContent="Rendering...";b.disabled=true;const r=await api("/api/rehook",{file:b.dataset.f,hook:v});b.disabled=false;b.textContent="Apply hook";if(r.error)alert(r.error);else{last="";poll()}}
function copy(b){navigator.clipboard.writeText(b.closest(".b").querySelector("textarea").value);b.textContent="Copied";setTimeout(()=>b.textContent="Copy caption",1200)}
const label=s=>{if(s.state=="live"){let t="LIVE, recording";if(s.chat)t+=s.chat_ok?` · chat ${s.chat_10s} msgs/10s`:" · chat connecting..."+(s.chat_err?" ("+s.chat_err.slice(0,70)+")":"");return t}
 return {offline:"waiting for the stream to go live"+(s.reason?" ("+s.reason.slice(0,110)+")":""),connecting:"connecting...",stopped:"stopped"}[s.state]||s.state};
const safeState=st=>["live","offline","connecting","stopped"].includes(st)?st:"stopped";
const card=c=>`<div class=card><video src="/clips/${encodeURIComponent(c.file)}?v=${Number(c.rev)||0}" controls preload=metadata></video><div class=b><div class=m>${esc(c.channel)} · score ${Number(c.score)||0}${c.delay!=null?" · ready "+Math.max(1,Math.round(c.delay/60))+" min after":""}</div><div class=hk><div class=ch>${(c.hook_options||[]).map(o=>`<button class=chip data-v="${esc(o)}" onclick="useHook(this)">${esc(o.replace(/[\[\]]/g,""))}</button>`).join("")}</div><input type=text class=hin value="${esc(c.hook_text||c.hook)}" maxlength=100 title="Words in [brackets] are highlighted"><button data-f="${esc(c.file)}" onclick="applyHook(this)">Apply hook</button></div>${(c.notes||[]).length?`<div class=m style="color:#e6b422">Warning: ${esc(c.notes.join(" | "))}</div>`:""}<textarea readonly>${esc(c.caption)}</textarea><div class=r><a class="btn p" href="/clips/${encodeURIComponent(c.file)}" download>Download</a><button onclick="copy(this)">Copy caption</button>${c.wide?`<a class=btn href="/clips/${String(c.wide).split("/").map(encodeURIComponent).join("/")}" download>Wide original</a>`:""}</div></div></div>`;
async function poll(){try{const s=await (await fetch("/api/state")).json();S={};s.streamers.forEach(x=>S[x.name]=x);
 $("SL").innerHTML=s.streamers.map(x=>`<div class=row><span class="dot ${safeState(x.state)}"></span><div class=g><b>${esc(x.name)}</b> <span class=m>${esc(label(x))} · ${Number(x.clips)||0} clips · ${esc(x.lang||"auto")}${x.thresh!=null?" · thresh "+Number(x.thresh):""}${x.game?" · "+esc(x.game):""}</span>${x.log?`<div class=m>${esc(x.log.trim().split("\n").pop())}</div>`:""}</div><button data-name="${esc(x.name)}" onclick="edit(this.dataset.name)">Edit</button><button data-name="${esc(x.name)}" onclick="toggle(this.dataset.name)">${x.alive?"Stop":"Start"}</button><button class=d data-name="${esc(x.name)}" onclick="del(this.dataset.name)" title="Remove channel">✕</button></div>`).join("")||'<span class=m>No streamers yet. Paste a channel URL above.</span>';
 const sig=JSON.stringify(s.clips.map(c=>c.file+"."+(c.rev||0)));const typing=document.activeElement&&document.activeElement.classList.contains("hin");if(sig!==last&&!typing){last=sig;$("CL").innerHTML=s.clips.map(card).join("")||'<span class=m>No clips yet.</span>'}}catch(e){}}

let pImg=null,box=null,drag=null;const cv=$("FC"),ctx2=cv.getContext("2d");
function openPicker(){$("M").classList.add("open");parseCurrentCam();drawCam();if($("U").value.trim()&&!pImg)grabLive()}
function closePicker(){$("M").classList.remove("open")}
function parseCurrentCam(){const v=$("C").value.trim().split(",").map(Number);if(v.length===4&&v.every(n=>!isNaN(n))&&v[2]>0&&v[3]>0)box={x:v[0],y:v[1],w:v[2],h:v[3]};else box=null;updatePV()}
function updatePV(){$("PV").textContent=box?`${box.x.toFixed(2)},${box.y.toFixed(2)},${box.w.toFixed(2)},${box.h.toFixed(2)}`:"none"}
function setPreset(x,y,w,h){box=(x==null)?null:{x,y,w,h};updatePV();drawCam()}
function applyCam(){$("C").value=box?`${box.x.toFixed(2)},${box.y.toFixed(2)},${box.w.toFixed(2)},${box.h.toFixed(2)}`:"";closePicker()}
function setImage(src){const im=new Image();im.onload=()=>{pImg=im;cv.width=im.naturalWidth;cv.height=im.naturalHeight;drawCam();$("PM").textContent="Drag a rectangle over the facecam, then click Apply Coordinates."};im.src=src}
async function grabLive(){const url=$("U").value.trim();if(!url){$("PM").textContent="Paste a Channel URL first, or click Upload Screenshot.";return}$("PM").textContent="Grabbing frame from stream...";const r=await api("/api/snapshot",{url});if(r.error)$("PM").textContent=r.error;else setImage(r.image)}
function loadImgFile(inp){const f=inp.files&&inp.files[0];if(!f)return;const rd=new FileReader();rd.onload=e=>setImage(e.target.result);rd.readAsDataURL(f)}
function drawCam(){ctx2.clearRect(0,0,cv.width,cv.height);if(pImg)ctx2.drawImage(pImg,0,0,cv.width,cv.height);else{ctx2.fillStyle="#181520";ctx2.fillRect(0,0,cv.width,cv.height);ctx2.fillStyle="#9a95a8";ctx2.font="16px system-ui";ctx2.textAlign="center";ctx2.fillText("Click 'Grab Live Frame' or 'Upload Screenshot'",cv.width/2,cv.height/2)}
 if(box){const rx=box.x*cv.width,ry=box.y*cv.height,rw=box.w*cv.width,rh=box.h*cv.height;ctx2.fillStyle="rgba(251,64,178,0.22)";ctx2.fillRect(rx,ry,rw,rh);ctx2.strokeStyle="#fb40b2";ctx2.lineWidth=Math.max(2,cv.width/260);ctx2.strokeRect(rx,ry,rw,rh)}}
function evPos(e){const r=cv.getBoundingClientRect();return {x:Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),y:Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))}}
cv.addEventListener("mousedown",e=>{drag=evPos(e)});
window.addEventListener("mousemove",e=>{if(!drag)return;const p=evPos(e);box={x:Math.min(drag.x,p.x),y:Math.min(drag.y,p.y),w:Math.max(0.02,Math.abs(p.x-drag.x)),h:Math.max(0.02,Math.abs(p.y-drag.y))};updatePV();drawCam()});
window.addEventListener("mouseup",()=>{drag=null});

poll();setInterval(poll,4000);
</script>"""


def cmd_serve(a) -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(STATE, exist_ok=True)
    port = getattr(a, "port", 8000) or 8000

    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def allowed(self):
            host = (self.headers.get("Host") or "").lower()
            origin = (self.headers.get("Origin") or "").lower()
            valid_hosts = (f"localhost:{port}", f"127.0.0.1:{port}")
            valid_origins = ("", f"http://localhost:{port}", f"http://127.0.0.1:{port}")
            return host in valid_hosts and origin in valid_origins

        def _security_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")

        def send(self, code, body, ctype="application/json; charset=utf-8"):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self._security_headers()
            self.end_headers()
            self.wfile.write(b)

        def send_clip(self):
            p = os.path.realpath(self.translate_path(self.path.split("?", 1)[0]))
            clips_root = os.path.realpath(OUT)
            if (
                os.path.commonpath([clips_root, p]) != clips_root
                or not p.lower().endswith((".mp4", ".jpg", ".jpeg", ".png", ".webp"))
                or not os.path.isfile(p)
            ):
                return self.send(404, "{}")
            size = os.path.getsize(p)
            start, end, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
            if m:
                a0, b0 = m.groups()
                if a0 == "" and b0:
                    start = max(0, size - int(b0))
                elif a0:
                    start, end = int(a0), min(size - 1, int(b0)) if b0 else size - 1
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self._security_headers()
                    self.end_headers()
                    return
                code = 206
            try:
                self.send_response(code)
                self.send_header("Content-Type", self.guess_type(p))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                self._security_headers()
                if code == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                with open(p, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(65536, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (ConnectionError, TimeoutError):
                pass

        def do_GET(self):
            if not self.allowed():
                return self.send(403, "{}")
            clean_path = self.path.split("?", 1)[0]
            if clean_path in ("/", "/index.html"):
                self.send(200, PAGE, "text/html; charset=utf-8")
            elif clean_path == "/api/state":
                self.send(200, json.dumps(state(), ensure_ascii=False))
            elif clean_path.startswith("/clips/"):
                self.send_clip()
            else:
                self.send(404, "{}")

        def do_POST(self):
            if not self.allowed():
                return self.send(403, '{"error": "forbidden"}')
            try:
                raw_len = self.headers.get("Content-Length", "0")
                try:
                    content_len = int(raw_len)
                except ValueError:
                    return self.send(400, '{"error": "invalid content-length"}')
                if content_len < 0 or content_len > 1_048_576:
                    return self.send(413, '{"error": "request body too large"}')
                d = json.loads(self.rfile.read(content_len) or b"{}")
                if self.path == "/api/watch":
                    name = spawn(d["url"], d.get("cam"), d.get("chat", True), d.get("lang"), d.get("context"), d.get("thresh"))
                    self.send(200, json.dumps({"ok": True, "name": name}, ensure_ascii=False))
                elif self.path == "/api/stop":
                    stop(d["name"])
                    self.send(200, '{"ok":true}')
                elif self.path == "/api/rehook":
                    m = rehook(
                        d["file"],
                        d.get("hook"),
                        hook_keyword=d.get("hook_keyword"),
                        yellow_words=d.get("yellow_words"),
                        theme=d.get("theme", "reference_3color"),
                        emojis=d.get("emojis"),
                        trim_start=d.get("trim_start"),
                        trim_end=d.get("trim_end"),
                    )
                    self.send(200, json.dumps({"ok": True, "hook": m["hook"], "rev": m["rev"]}, ensure_ascii=False))
                elif self.path == "/api/remove":
                    remove_streamer(d["name"])
                    self.send(200, '{"ok":true}')
                elif self.path == "/api/snapshot":
                    self.send(200, json.dumps({"ok": True, "image": snapshot_stream(d.get("url", ""))}, ensure_ascii=False))
                else:
                    self.send(404, "{}")
            except Exception as e:
                self.send(400, json.dumps({"error": str(e)}, ensure_ascii=False))

    class Srv(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
                return
            super().handle_error(request, client_address)

    print(f"dashboard: http://localhost:{port}  (Ctrl-C stops the dashboard and all watchers)", flush=True)
    srv = Srv(("127.0.0.1", port), H)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for n in list(WATCHERS):
            stop(n)


def cmd_check(a) -> None:
    """Step-by-step test of one channel. Prints the real error when something fails."""
    url = norm_url(a.src)
    name = slug(url)
    print(f"Channel: {url}")
    if not shutil.which("streamlink"):
        print("[FAIL] streamlink not found -> pip install streamlink")
        return
    v = subprocess.run(["streamlink", "--version"], capture_output=True).stdout.decode(errors="replace").strip()
    print(f"[info] {v}  (if a LIVE channel fails below, update it: pip install -U streamlink)")
    live, reason = stream_check(url)
    print(f"[{'OK  ' if live else 'FAIL'}] stream check: {'channel is live and readable' if live else reason}")
    if not live and "No playable streams" in reason:
        print("       (that message normally just means the channel is offline right now)")
    if live:
        m = stream_meta(url)
        print(f"[info] title={m.get('title')!r} game={m.get('game')!r}")
    if "twitch.tv" in url:
        ch = Chat(name)
        print("       testing chat for 12 seconds...", flush=True)
        time.sleep(12)
        print(
            f"[{'OK  ' if ch.ok else 'FAIL'}] chat connection",
            f"({len(ch.t)} messages in 12 s)" if ch.ok else f"-> {ch.err or 'no answer from Twitch chat'}",
        )


def cmd_pair(a) -> None:
    """Pair this local machine with a Clipper Pro Vercel dashboard using a generated worker token."""
    res = pair_worker(a.token, a.api, name=getattr(a, "name", None))
    print(f"[OK  ] Paired worker '{res.get('name', 'local-worker')}' (id={res.get('worker_id', 'ok')}) -> {a.api}")
    print("       Run `python clipper.py worker` to start syncing channels, clips, and jobs with your dashboard.")


def _execute_cloud_job(client: CloudSyncClient, job: dict[str, Any]) -> None:
    job_id = str(job["id"])
    jtype = str(job.get("type") or "")
    payload = job.get("payload") or {}
    client.update_job(job_id, "running")
    try:
        if jtype == "watch_start":
            safe_url = validate_public_url(payload["url"])
            name = spawn(
                safe_url,
                payload.get("cam"),
                payload.get("use_chat", True),
                payload.get("lang"),
                payload.get("context"),
                payload.get("thresh"),
            )
            client.update_job(job_id, "completed", {"channel": name})
        elif jtype == "watch_stop":
            target_slug = str(payload.get("slug") or "")
            if not NAME_RE.fullmatch(target_slug):
                raise ValueError("Invalid channel slug")
            stop(target_slug)
            client.update_job(job_id, "completed", {"channel": target_slug})
        elif jtype == "snapshot":
            img = snapshot_stream(payload["url"])
            client.update_job(job_id, "completed", {"image": img})
        elif jtype in ("re_render", "trim"):
            meta = rehook(
                payload["file"],
                payload.get("hook_text") or payload.get("hook") or "",
                hook_keyword=payload.get("hook_keyword"),
                yellow_words=payload.get("yellow_words"),
                theme=payload.get("caption_theme") or "reference_3color",
                emojis=payload.get("emojis"),
                trim_start=payload.get("trim_start"),
                trim_end=payload.get("trim_end"),
            )
            client.sync_clip(meta)
            client.update_job(job_id, "completed", {"file": meta["file"], "rev": meta["rev"]})
        elif jtype == "clip_url":
            url = validate_public_url(payload["url"])
            cam = cam_arg(payload["cam"]) if payload.get("cam") else None
            max_n = max(1, min(10, int(payload.get("max", 3))))
            thresh = parse_thresh(payload.get("thresh", 2.0))
            if thresh is None:
                thresh = 2.0
            sh(["yt-dlp", "-f", "best[height<=720]/best", "-o", "vod.%(ext)s", "--force-overwrites", "--", url])
            vods = glob.glob("vod.*")
            if not vods:
                raise ClipError("yt-dlp did not produce a video file")
            src = vods[0]
            ms = find_moments(src, max_n=max_n, thresh=thresh)
            made = []
            for t, s in ms:
                m = make_clip(
                    src, t, s, cam, payload.get("tag") or slug(url),
                    lang=payload.get("lang"), glossary=payload.get("context"),
                    sync_client=client,
                )
                made.append(m["file"])
            client.update_job(job_id, "completed", {"clips": made})
        else:
            raise ValueError(f"Unsupported job type: {jtype}")
    except Exception as e:
        logger.error("Job %s (%s) failed: %s", job_id, jtype, e)
        client.update_job(job_id, "failed", error=short(e))


def cmd_worker(a) -> None:
    """Run the paired local worker daemon: sends heartbeats, polls cloud jobs, and manages live watchers."""
    cfg = load_worker_config()
    api_url = getattr(a, "api", None) or cfg.get("api_url")
    token = getattr(a, "token", None) or cfg.get("token")
    if not api_url or not token:
        sys.exit("Worker is not paired yet. Run: python clipper.py pair --token <WORKER_TOKEN> --api <VERCEL_URL>")

    client = CloudSyncClient(api_url, token, cfg.get("worker_id"), cfg.get("name"))
    poll_interval = max(2, int(getattr(a, "interval", 5) or 5))
    print(f"Clipper Pro Worker online -> {api_url} (polling every {poll_interval}s, Ctrl-C to stop)", flush=True)
    try:
        while True:
            try:
                cur_state = state()
                active = sum(1 for s in cur_state["streamers"] if s.get("alive"))
                client.heartbeat(active_captures=active, channels=cur_state["streamers"])
                jobs = client.poll_jobs()
                for job in jobs:
                    _execute_cloud_job(client, job)
            except Exception as e:
                logger.warning("Worker sync cycle error: %s", short(e))
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\nStopping worker and active watchers...", flush=True)
    finally:
        for n in list(WATCHERS):
            stop(n)
