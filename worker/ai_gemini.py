"""Optional Google AI Studio Gemini integration with free-tier protection and 100% local fallback.

Default model: gemini-3.5-flash-lite (override via GEMINI_MODEL).
Env vars:
  GEMINI_API_KEY         - Google AI Studio API key (optional; skips gracefully if unset)
  GEMINI_MODEL           - Model name (default: gemini-3.5-flash-lite)
  GEMINI_RPM_LIMIT       - Free-tier per-minute ceiling (default: 10)
  GEMINI_RPD_LIMIT       - Free-tier daily ceiling (default: 200)
  GEMINI_TIMEOUT_SEC     - Request timeout in seconds (default: 15)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .style import (
    censor_text,
    censor_word,
    hashtags,
    hook_candidates,
    moment_signals,
    norm_token,
    pick_emojis,
)
from .utils import STATE, get_logger, read_json, write_json

logger = get_logger("clipper.gemini")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
COOLDOWN_SECONDS = 60.0

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "fixes": {
            "type": "OBJECT",
            "description": "Map of stringified 0-based word index to corrected replacement (1-3 words max).",
        },
        "hook": {
            "type": "STRING",
            "description": "Punchy Sentence-case hook title (max 8 words, same language, faithful to transcript).",
        },
        "hook_keyword": {
            "type": "STRING",
            "description": "1 verbatim keyword from hook to highlight in cyan uppercase.",
        },
        "yellow_words": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2-6 high-impact or context words from the transcript to highlight in yellow.",
        },
        "emojis": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2 expressive emojis matching the clip mood.",
        },
        "caption": {
            "type": "STRING",
            "description": "Social-ready TikTok/Reels/Shorts caption without hashtags.",
        },
        "tags": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2-4 relevant hashtags without leading #.",
        },
    },
    "required": ["fixes", "hook", "hook_keyword", "yellow_words", "emojis", "caption", "tags"],
}


class GeminiQuotaGuard:
    """Persistent daily & per-minute request counter with automatic 60s HTTP 429 cooldown."""

    def __init__(self, path: str | None = None, rpm_limit: int | None = None, rpd_limit: int | None = None):
        self.path = path or os.path.join(STATE, "gemini_quota.json")
        self.rpm_limit = rpm_limit if rpm_limit is not None else int(os.environ.get("GEMINI_RPM_LIMIT", "10"))
        self.rpd_limit = rpd_limit if rpd_limit is not None else int(os.environ.get("GEMINI_RPD_LIMIT", "200"))

    def _load(self, now: float) -> dict[str, Any]:
        today = time.strftime("%Y-%m-%d", time.gmtime(now))
        data = read_json(self.path, {})
        if data.get("day") != today:
            data = {"day": today, "daily_count": 0, "minute_ts": [], "cooldown_until": 0.0}
        data["minute_ts"] = [float(t) for t in data.get("minute_ts", []) if now - float(t) < 60.0]
        data["cooldown_until"] = float(data.get("cooldown_until", 0.0))
        data["daily_count"] = int(data.get("daily_count", 0))
        return data

    def can_request(self, now: float | None = None) -> tuple[bool, str]:
        ts = time.time() if now is None else now
        d = self._load(ts)
        if ts < d["cooldown_until"]:
            rem = int(d["cooldown_until"] - ts) + 1
            return False, f"429 cooldown active ({rem}s remaining)"
        if d["daily_count"] >= self.rpd_limit:
            return False, f"daily free-tier limit reached ({d['daily_count']}/{self.rpd_limit})"
        if len(d["minute_ts"]) >= self.rpm_limit:
            return False, f"per-minute free-tier limit reached ({len(d['minute_ts'])}/{self.rpm_limit})"
        return True, "ok"

    def record_request(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        d = self._load(ts)
        d["daily_count"] += 1
        d["minute_ts"].append(ts)
        write_json(self.path, d)
        return d

    def trigger_cooldown(self, seconds: float = COOLDOWN_SECONDS, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        d = self._load(ts)
        d["cooldown_until"] = ts + seconds
        write_json(self.path, d)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        d = self._load(ts)
        return {
            "day": d["day"],
            "daily_count": d["daily_count"],
            "daily_limit": self.rpd_limit,
            "minute_count": len(d["minute_ts"]),
            "minute_limit": self.rpm_limit,
            "cooldown_remaining": max(0, int(d["cooldown_until"] - ts)),
        }


def apply_gemini_fixes(
    words: list[tuple[Any, ...]],
    fixes: dict[str, str] | None,
) -> list[tuple[Any, ...]]:
    """Apply Gemini word-index fixes (1-3 words max per index) while preserving Whisper timestamps 100%."""
    if not words or not isinstance(fixes, dict):
        return list(words)
    out = list(words)
    for k, replacement in fixes.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if not (0 <= idx < len(out)):
            continue
        cleaned = " ".join(str(replacement or "").split())
        if not cleaned or len(cleaned.split()) > 3 or len(cleaned) > 48:
            continue
        # Preserve original start/end timestamps and trailing fields (like confidence)
        orig = out[idx]
        out[idx] = (orig[0], orig[1], cleaned) + tuple(orig[3:])
    return out


def sanitize_gemini_payload(
    raw: dict[str, Any],
    words: list[tuple[Any, ...]],
    censor_enabled: bool = True,
) -> dict[str, Any]:
    """Validate, clamp, and run bilingual EN/ES profanity censoring AFTER Gemini output."""
    fixes_in = raw.get("fixes") if isinstance(raw.get("fixes"), dict) else {}
    fixes: dict[str, str] = {}
    for k, v in fixes_in.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(words):
            val = " ".join(str(v or "").split())
            if val and len(val.split()) <= 3:
                if censor_enabled:
                    val, _ = censor_text(val)
                fixes[str(idx)] = val

    hook = " ".join(str(raw.get("hook") or "").split())
    # Clamp hook to max 8 words
    hook_tokens = hook.split()[:8]
    hook = " ".join(hook_tokens)
    if censor_enabled:
        hook, _ = censor_text(hook)

    hook_keyword = " ".join(str(raw.get("hook_keyword") or "").split())
    if censor_enabled and hook_keyword:
        hook_keyword, _ = censor_word(hook_keyword)
    # Ensure hook_keyword is verbatim inside hook
    if hook_keyword:
        hk_norm = norm_token(hook_keyword)
        matched_tok = next((t for t in hook.split() if norm_token(t) == hk_norm), "")
        hook_keyword = matched_tok.strip(".,!?¿¡\"'") if matched_tok else ""

    yw_raw = raw.get("yellow_words") if isinstance(raw.get("yellow_words"), list) else []
    yellow_words: list[str] = []
    for item in yw_raw:
        s = " ".join(str(item or "").split())
        if not s:
            continue
        if censor_enabled:
            s, _ = censor_text(s)
        nt = norm_token(s)
        if nt and nt not in {norm_token(x) for x in yellow_words}:
            yellow_words.append(s)
        if len(yellow_words) >= 6:
            break

    em_raw = raw.get("emojis") if isinstance(raw.get("emojis"), list) else []
    emojis = [str(e).strip() for e in em_raw if str(e).strip()][:2]

    caption = " ".join(str(raw.get("caption") or "").split())[:220]
    if censor_enabled:
        caption, _ = censor_text(caption)

    tags_raw = raw.get("tags") if isinstance(raw.get("tags"), list) else []
    tags: list[str] = []
    for t in tags_raw:
        cleaned = re.sub(r"[^A-Za-z0-9áéíóúüñÁÉÍÓÚÜÑ]+", "", str(t or "").lstrip("#")).lower()
        if cleaned and len(cleaned) >= 2 and cleaned not in tags:
            if censor_enabled:
                cleaned, _ = censor_word(cleaned)
                cleaned = cleaned.replace("*", "")
            if cleaned:
                tags.append(cleaned)
        if len(tags) >= 4:
            break

    return {
        "fixes": fixes,
        "hook": hook,
        "hook_keyword": hook_keyword,
        "yellow_words": yellow_words,
        "emojis": emojis,
        "caption": caption,
        "tags": tags,
    }


def local_fallback_polish(
    words: list[tuple[Any, ...]],
    near_words: list[tuple[Any, ...]],
    ctx: dict[str, Any] | None,
    keywords: set[str],
    tag: str,
    lg: str | None,
    score: int,
    seed: str,
    reason: str = "local",
    censor_enabled: bool = True,
) -> dict[str, Any]:
    """Deterministic 100%-local polish engine used when Gemini is disabled, throttled, or fails."""
    ctx = ctx or {}
    sig = moment_signals(words, near_words, keywords, ctx, tag)
    options = hook_candidates(sig, ctx, tag, lg, seed)
    raw_hook = options[0] if options else f"{tag} highlight"
    bracket_m = re.search(r"\[([^\]]+)\]", raw_hook)
    hook_keyword = bracket_m.group(1).split()[0] if bracket_m else ""
    hook_clean = raw_hook.replace("[", "").replace("]", "")
    if censor_enabled:
        hook_clean, _ = censor_text(hook_clean)
        if hook_keyword:
            hook_keyword, _ = censor_word(hook_keyword)
    emojis_str = pick_emojis(hook_clean + " " + (ctx.get("title") or ""), sig["profanity"], score)
    emojis = [e for e in emojis_str.split() if e][:2]
    tag_str = hashtags(tag, ctx.get("game"), lg, keywords)
    tags = [t.lstrip("#") for t in tag_str.split() if t.startswith("#")][:4]
    yellow_words = sorted(keywords)[:6]
    return {
        "fixes": {},
        "hook": hook_clean,
        "hook_keyword": hook_keyword,
        "hook_options": options,
        "yellow_words": yellow_words,
        "emojis": emojis,
        "caption": f"{hook_clean} {' '.join(emojis)}".strip(),
        "tags": tags,
        "ai_mode": "local",
        "fallback_reason": reason,
    }


def polish_clip_with_gemini(
    words: list[tuple[Any, ...]],
    near_words: list[tuple[Any, ...]],
    ctx: dict[str, Any] | None,
    keywords: set[str],
    glossary: str | None,
    tag: str,
    lg: str | None,
    score: int,
    seed: str,
    quota_guard: GeminiQuotaGuard | None = None,
    censor_enabled: bool = True,
    opener: Any = None,
) -> dict[str, Any]:
    """Call Google AI Studio Gemini API with structured JSON output + free-tier protection + local fallback."""
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    model = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    timeout_s = float(os.environ.get("GEMINI_TIMEOUT_SEC", "15"))

    if not api_key:
        return local_fallback_polish(words, near_words, ctx, keywords, tag, lg, score, seed, reason="no_api_key", censor_enabled=censor_enabled)
    if not words:
        return local_fallback_polish(words, near_words, ctx, keywords, tag, lg, score, seed, reason="empty_transcript", censor_enabled=censor_enabled)

    guard = quota_guard or GeminiQuotaGuard()
    allowed, block_reason = guard.can_request()
    if not allowed:
        logger.info("Gemini skipped (%s); using local deterministic fallback", block_reason)
        return local_fallback_polish(words, near_words, ctx, keywords, tag, lg, score, seed, reason=block_reason, censor_enabled=censor_enabled)

    indexed_words = " ".join(f"[{i}]{w[2]}" for i, w in enumerate(words[:140]))
    ctx = ctx or {}
    prompt = (
        f"You are a viral short-form video editor polishing a livestream clip from {tag}.\n"
        f"Language: {lg or 'auto'} | Game: {ctx.get('game') or 'unknown'} | Title: {ctx.get('title') or 'unknown'} | Glossary: {glossary or 'none'}.\n"
        f"Indexed Whisper transcript:\n{indexed_words}\n\n"
        "Return strict JSON matching the schema:\n"
        "- fixes: object mapping word index string to corrected text (1-3 words max, ONLY obvious Whisper typos/names, preserve timestamps).\n"
        "- hook: punchy Sentence-case curiosity title (max 8 words, same language, faithful to transcript, no hashtags, no emojis).\n"
        "- hook_keyword: 1 verbatim word from hook to highlight in cyan uppercase.\n"
        "- yellow_words: 2-6 high-impact or context words from the transcript to highlight in yellow.\n"
        "- emojis: exactly 2 expressive emojis matching the clip mood.\n"
        "- caption: engaging social-ready TikTok/Reels/Shorts caption (no hashtags).\n"
        "- tags: 2-4 relevant lowercase hashtags without '#'."
    )

    safe_model = urllib.parse.quote(model, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 512,
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    guard.record_request()
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        cand = (body.get("candidates") or [{}])[0]
        parts = ((cand.get("content") or {}).get("parts") or [{}])
        raw_text = "".join(str(p.get("text") or "") for p in parts).strip()
        # Strip accidental markdown code fences if present
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.S)
        parsed = json.loads(raw_text)
        sanitized = sanitize_gemini_payload(parsed, words, censor_enabled=censor_enabled)
        if not sanitized["hook"]:
            raise ValueError("Gemini returned an empty hook")
        # Blend local options so the user always has alternative hook chips in the UI
        local_res = local_fallback_polish(words, near_words, ctx, keywords, tag, lg, score, seed, reason="options", censor_enabled=censor_enabled)
        sanitized["hook_options"] = list(dict.fromkeys([sanitized["hook"]] + local_res["hook_options"]))[:4]
        if not sanitized["emojis"]:
            sanitized["emojis"] = local_res["emojis"]
        if not sanitized["tags"]:
            sanitized["tags"] = local_res["tags"]
        if not sanitized["caption"]:
            sanitized["caption"] = f"{sanitized['hook']} {' '.join(sanitized['emojis'])}".strip()
        sanitized["ai_mode"] = f"gemini:{model}"
        return sanitized
    except urllib.error.HTTPError as e:
        if e.code == 429:
            guard.trigger_cooldown(COOLDOWN_SECONDS)
            logger.warning("Gemini HTTP 429 rate-limited; entered %ss cooldown and fell back locally", int(COOLDOWN_SECONDS))
            reason = "http_429_cooldown"
        else:
            logger.warning("Gemini HTTP %s error; falling back locally", e.code)
            reason = f"http_{e.code}"
        return local_fallback_polish(words, near_words, ctx, keywords, tag, lg, score, seed, reason=reason, censor_enabled=censor_enabled)
    except Exception as e:
        logger.warning("Gemini polish failed (%s); falling back locally", e)
        return local_fallback_polish(words, near_words, ctx, keywords, tag, lg, score, seed, reason=str(e)[:100], censor_enabled=censor_enabled)


def test_gemini_connectivity() -> tuple[str, str]:
    """Non-fatal diagnostic check for `clipper.py doctor`. Returns (status: OK|SKIP|FAIL, detail)."""
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    model = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    if not api_key:
        return "SKIP", "GEMINI_API_KEY not set (local deterministic mode active)"
    safe_model = urllib.parse.quote(model, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}"
    req = urllib.request.Request(url, headers={"x-goog-api-key": api_key}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                return "OK", f"model {model} reachable"
            return "FAIL", f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        if e.code == 429:
            return "OK", f"key valid (currently rate-limited 429; 60s cooldown protects free tier)"
        return "FAIL", f"HTTP {e.code} checking {model}"
    except Exception as e:
        return "FAIL", str(e)[:120]


def llm_hooks(words, ctx, glossary, tag, lg):
    """Legacy Anthropic hook helper preserved for backwards compatibility when ANTHROPIC_API_KEY is set."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or not words:
        return []
    text = " ".join(w[2] for w in words)[:1500]
    prompt = (
        f"You write the on-screen hook (the text pinned above a short vertical clip) for a highlight from {tag}'s stream.\n"
        f"Stream title: {ctx.get('title') or 'unknown'}. Game: {ctx.get('game') or 'unknown'}. Notes: {glossary or 'none'}.\n"
        f"Transcript of the clip: {text}\n\n"
        "The viewer must feel an OPEN LOOP: curious enough to watch to the end for the answer. Rules: 4-9 words; same language as the transcript; "
        "never repeat or quote what the streamer says; tease the situation or the stakes WITHOUT revealing the outcome; "
        "use only what the transcript/title/notes support (no invented facts, no lies); no hashtags, no emojis, no ALL CAPS; "
        "wrap the 1-2 most intriguing words in [square brackets].\n"
        'Reply with JSON only: {"hooks": ["...", "...", "..."]} (three different options, best first).'
    )
    body = {"model": os.environ.get("CLIPPER_MODEL", "claude-haiku-5-5"), "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        json.dumps(body).encode("utf-8"),
        {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
    )
    try:
        r = json.load(urllib.request.urlopen(req, timeout=25))
        hooks = json.loads(re.search(r"\{.*\}", r["content"][0]["text"], re.S).group(0))["hooks"]
        return [" ".join(h.split())[:100] for h in hooks if isinstance(h, str) and h.strip()][:3]
    except Exception as e:
        logger.warning("Anthropic hooks failed: %s", e)
        return []
