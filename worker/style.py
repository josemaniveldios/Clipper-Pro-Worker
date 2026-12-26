"""Caption styling, bilingual EN/ES profanity censoring, context replacements, curiosity hooks, and ASS writer."""
from __future__ import annotations

import os
import random
import re
from typing import Any, Iterable

from .utils import ass_time

# ASS BGR color constants matching the reference clip style
COL_WHITE = "&H00FFFFFF&"
COL_CYAN = "&H00FDE321&"       # RGB #21E3FD (active spoken word)
COL_HOOK_CYAN = "&H00FFBB1D&"  # RGB #1DBBFF (hook highlight keyword)
COL_YELLOW = "&H0002E4FC&"     # RGB #FCE402 (high-impact / censored / context word)
COL_MAGENTA = "&H00B240FB&"    # RGB #FB40B2 (neon gaming accent)

CAPTION_THEMES: dict[str, dict[str, str]] = {
    "reference_3color": {
        "label": "Reference 3-Color",
        "base": COL_WHITE,
        "active": COL_CYAN,
        "emphasis": COL_YELLOW,
        "hook_keyword": COL_HOOK_CYAN,
    },
    "minimal_white": {
        "label": "Minimal White",
        "base": COL_WHITE,
        "active": COL_WHITE,
        "emphasis": COL_YELLOW,
        "hook_keyword": COL_WHITE,
    },
    "neon_gaming": {
        "label": "Neon Gaming",
        "base": COL_WHITE,
        "active": COL_MAGENTA,
        "emphasis": COL_CYAN,
        "hook_keyword": COL_MAGENTA,
    },
}

# Bilingual (EN + ES) profanity list for automatic TikTok/Reels-safe censorship
PROFANE_EXACT = {
    "fuck", "fucks", "fucker", "fuckers", "fucking", "fucked", "fuckin", "motherfucker", "motherfucking",
    "shit", "shits", "shitty", "shitting", "bullshit", "bitch", "bitches", "bitching",
    "asshole", "assholes", "bastard", "bastards", "cunt", "cunts", "dick", "dicks", "cock", "pussy", "whore", "slut",
    "puta", "putas", "puto", "putos", "putada", "putazo", "putisimo", "putísimo", "hijueputa", "hdp",
    "mierda", "mierdas", "joder", "jodido", "jodida", "jodete", "jódete", "verga", "vergas", "vergazo",
    "chinga", "chingar", "chingado", "chingada", "chingon", "chingón", "chingadera", "pinche", "pinches",
    "coño", "cono", "cabron", "cabrón", "cabrones", "cabrona", "pendejo", "pendeja", "pendejos",
    "carajo", "culero", "culera", "boludo", "boluda", "pelotudo", "pelotuda", "concha", "conchetumare",
    "marica", "maricon", "maricón", "mamon", "mamón", "gilipollas", "hostia", "ostia", "capullo",
    "malparido", "gonorrea", "no_mames",
}

EMPHASIS_WORDS = {
    "goddamn", "goddammit", "damn", "dammit", "wtf", "omg", "insane", "crazy", "annoying", "impossible",
    "wreck", "wrecks", "wrecked", "destroyed", "broken", "clutch", "dead", "died", "killed", "bro", "bruh",
    "thousand", "million", "hundred", "never", "always", "literally", "actually", "curb", "bumper",
    "locura", "brutal", "imposible", "increible", "increíble", "golazo", "maldito", "maldita", "dios",
    "bestia", "epico", "épico", "revento", "reventó", "destrozo", "destrozó", "muero", "muerto",
    "caballo", "fuego", "roto", "nunca", "siempre", "literal", "manera", "loco", "loca", "jaja", "jajaja",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "is", "are", "was",
    "were", "be", "been", "this", "that", "these", "those", "it", "its", "my", "your", "his", "her", "our",
    "their", "you", "me", "him", "we", "they", "what", "when", "where", "who", "how", "why", "so", "just",
    "out", "up", "down", "all", "one", "not", "no", "yes", "do", "does", "did", "have", "has", "had", "get",
    "got", "can", "cant", "will", "would", "could", "should", "from", "about", "into", "over", "after",
    "el", "la", "los", "las", "un", "una", "unos", "unas", "y", "o", "pero", "en", "de", "del", "al", "a",
    "por", "para", "con", "sin", "que", "qué", "es", "son", "era", "fue", "ser", "esta", "está", "esto",
    "ese", "esa", "eso", "mi", "tu", "su", "me", "te", "se", "nos", "le", "les", "lo", "yo", "tú", "él",
    "ella", "como", "cómo", "cuando", "donde", "quien", "muy", "mas", "más", "ya", "no", "si", "sí", "todo",
    "hay", "va", "voy", "vas", "van", "son", "aqui", "aquí", "ahi", "ahí", "alli", "allí", "porque",
}

TYPE_PATTERNS = {
    ty: re.compile(p, re.I)
    for ty, p in {
        "fail": r"\b(?:choc\w*|mur[ií]\w*|mor[ií]\w*|muert\w*|perd[ií]\w*|fall[eéó]\w*|roto|destru\w*|explot\w*|explod\w*|mataron|crash\w*|wreck\w*|died|dead|dying|lost|fail\w*|broke|rekt|killed|ca[ií]\w*)\b",
        "win": r"\b(?:gan[eéó]\w*|ganamos|logr[eéó]\w*|lo hice|por fin|clutch|won|win|finally|got it|let's go|[eé]pic[oa]|epic)\b",
        "funny": r"\b(?:ja(?:ja)+|je(?:je)+|haha\w*|lol|lmao|risa|funny|gracios\w*|chiste)\b",
        "shock": r"\b(?:no manches|no puede ser|no lo puedo creer|qu[eé] carajo|wtf|omg|no way|oh my god|holy|are you kidding|what the|incre[ií]ble|imposible|insane|crazy|locura|dios m[ií]o)\b",
    }.items()
}

AMOUNT_RE = re.compile(
    r"\$\s?\d[\d,.]*\s?(?:k|mil|million|millones)?"
    r"|\b\d[\d,.]*\s?(?:mil|k|million|millones|d[oó]lares|dollars|bucks|pesos|euros)\b"
    r"|\b(?:(?:un|a|one|two|dos|tres|cinco|diez)\s)?(?:mil|thousand|million|mill[oó]n|millones)\s+(?:d[oó]lares|dollars|bucks|pesos|euros)\b",
    re.I,
)

HOOKS = {
    "es": {
        "money": ["Esto le costó [{amt}] a {s}", "{s} no puede creer cuánto [cuesta] esto", "¿[{amt}] por esto? Mira la cara de {s}", "Espera a ver cuánto le costó a {s}"],
        "fail": ["Esto le salió [muy mal] a {s}", "Nadie vio venir lo que le pasó a {s}", "Mira cómo termina esto en {g}", "{s} no esperaba que pasara [esto]", "Esto en {g} acabó [peor] de lo que parece"],
        "win": ["{s} lo logró cuando [nadie] lo esperaba", "Mira lo que consigue {s} al [final]", "Esto no debería ser [posible] en {g}", "Nadie creía que {s} podía hacer esto"],
        "funny": ["No te rías de lo que hizo {s}", "[Aguanta] la risa hasta el final", "Prohibido reírse con esto de {s}"],
        "shock": ["{s} no puede [creer] lo que acaba de pasar", "Su reacción lo dice [todo]", "Mira la cara de {s} cuando pasa esto", "Lo que pasó en {g} dejó a {s} [sin palabras]", "Lo que pasó con {k} dejó a {s} sin palabras"],
        "rage": ["{s} perdió la [paciencia] en {g}", "Esto sacó de [quicio] a {s}", "Mira cómo explota {s} con esto"],
        "question": ["¿Qué acaba de pasar en {g}?", "¿Por qué {s} reacciona [así]?", "¿Viste lo que pasó con {k}?"],
        "default": ["Nadie esperaba esto de {s}", "Espera a ver lo que pasa en {g}", "Esto se pone [raro] en {g}", "Mira lo que pasa al [final]", "{s} no se esperaba esto"],
    },
    "en": {
        "money": ["This just cost {s} [{amt}]", "{s} can't believe how much this [costs]", "[{amt}] for this? Look at {s}'s face", "Wait until you see what this cost {s}"],
        "fail": ["This went [very wrong] for {s}", "Nobody saw this coming in {g}", "Watch how this ends in {g}", "{s} did not expect [this]", "This got [worse] than it looks"],
        "win": ["{s} pulled it off when [nobody] expected it", "Watch what {s} does at the [end]", "This shouldn't be [possible] in {g}", "Nobody thought {s} could do this"],
        "funny": ["Try not to laugh at what {s} did", "[Hold] the laugh until the end", "You can't watch this without laughing"],
        "shock": ["{s} can't [believe] what just happened", "That reaction says [everything]", "Watch {s}'s face when this happens", "What happened in {g} left {s} [speechless]", "What happened with {k} left {s} speechless"],
        "rage": ["{s} lost [it] in {g}", "This pushed {s} over the [edge]", "Watch {s} lose it over this"],
        "question": ["What just happened in {g}?", "Why is {s} reacting like [this]?", "Did you see what happened with {k}?"],
        "default": ["Nobody expected this from {s}", "Wait for what happens in {g}", "This gets [weird] in {g}", "Watch what happens at the [end]", "{s} wasn't ready for this"],
    },
}


def norm_token(s: Any) -> str:
    return re.sub(r"^[^\wáéíóúüñÁÉÍÓÚÜÑ]+|[^\wáéíóúüñÁÉÍÓÚÜÑ]+$", "", str(s or "")).lower()


def parse_context(ctx: dict[str, Any] | None, glossary: str | None) -> dict[str, Any]:
    """Parse stream metadata + user Context box into Whisper prompt, keyword set, and local word replacements.

    Users can list plain terms AND optional direct fixes with '=' or '->':
      e.g. "GTA 6, DjMaRiiO, de mario=DjMaRiiO, getea->GTA 6"
    """
    ctx = ctx or {}
    replacements: list[tuple[list[str], str]] = []
    terms: list[str] = []
    keywords: set[str] = set()
    for raw in re.split(r"[,;\n]+", glossary or ""):
        item = raw.strip()
        if not item:
            continue
        if "->" in item or "=" in item:
            sep = "->" if "->" in item else "="
            src, dst = (p.strip() for p in item.split(sep, 1))
            if src and dst:
                src_toks = [norm_token(x) for x in src.split() if norm_token(x)]
                if src_toks:
                    replacements.append((src_toks, dst))
                terms.append(dst)
        else:
            terms.append(item)
    replacements.sort(key=lambda pair: -len(pair[0]))  # longest phrases first
    for source in [ctx.get("author"), ctx.get("game"), ctx.get("title")] + terms:
        for tok in str(source or "").split():
            nt = norm_token(tok)
            if len(nt) >= 3 and nt not in STOPWORDS:
                keywords.add(nt)
    prompt_parts = [ctx.get("author"), ctx.get("title"), ctx.get("game")] + terms
    prompt = (". ".join(p for p in prompt_parts if p))[:400] or None
    return {"prompt": prompt, "keywords": keywords, "replacements": replacements}


def apply_local_replacements(words: list[tuple[Any, ...]], replacements: list[tuple[list[str], str]]) -> list[tuple[Any, ...]]:
    """Apply user-defined 'wrong=right' fixes locally (1 or multi-word) while keeping timestamps synced."""
    if not words or not replacements:
        return list(words)
    out: list[tuple[Any, ...]] = []
    i, n = 0, len(words)
    while i < n:
        matched = False
        for src_toks, dst in replacements:
            k = len(src_toks)
            if i + k <= n and [norm_token(words[i + j][2]) for j in range(k)] == src_toks:
                first_w, last_w = words[i][2], words[i + k - 1][2]
                lead_m = re.match(r"^[^\wáéíóúüñÁÉÍÓÚÜÑ]*", first_w)
                trail_m = re.search(r"[^\wáéíóúüñÁÉÍÓÚÜÑ]*$", last_w)
                lead_p = lead_m.group(0) if lead_m else ""
                trail_p = trail_m.group(0) if trail_m else ""
                out.append((words[i][0], words[i + k - 1][1], f"{lead_p}{dst}{trail_p}") + tuple(words[i][3:]))
                i += k
                matched = True
                break
        if not matched:
            out.append(words[i])
            i += 1
    return out


def censor_word(word: str) -> tuple[str, bool]:
    """Censor EN/ES profanity with '*' (e.g. fucking -> f*cking, mierda -> m*erda). Returns (text, was_censored)."""
    m = re.match(r"^([^\wáéíóúüñÁÉÍÓÚÜÑ]*)([\wáéíóúüñÁÉÍÓÚÜÑ]+)([^\wáéíóúüñÁÉÍÓÚÜÑ]*)$", str(word))
    if not m:
        return str(word), False
    pre, core, post = m.groups()
    low = core.lower()
    if low not in PROFANE_EXACT:
        return str(word), False
    idx = next((i for i, ch in enumerate(core) if i > 0 and ch.lower() in "aeiouáéíóúü"), min(1, len(core) - 1))
    censored = core[:idx] + "*" + core[idx + 1:]
    return f"{pre}{censored}{post}", True


def censor_text(text: str) -> tuple[str, bool]:
    """Censor every profane word in a sentence/caption/hook while preserving whitespace and punctuation."""
    if not text:
        return "", False
    had_any = False
    tokens = re.split(r"(\s+)", str(text))
    out: list[str] = []
    for tok in tokens:
        if not tok or tok.isspace():
            out.append(tok)
            continue
        cw, was_c = censor_word(tok)
        if was_c:
            had_any = True
        out.append(cw)
    return "".join(out), had_any


def is_emphasis_word(
    word: str,
    keywords: set[str],
    censored: bool = False,
    yellow_words: set[str] | None = None,
) -> bool:
    """Decide if a word deserves persistent yellow emphasis (profanity, context/AI yellow keyword, or number)."""
    if censored:
        return True
    nt = norm_token(word)
    if not nt or nt in STOPWORDS:
        return False
    if yellow_words and nt in yellow_words:
        return True
    if nt in keywords or nt in EMPHASIS_WORDS:
        return True
    if any(ch.isdigit() for ch in nt) or "$" in str(word) or "%" in str(word):
        return True
    return False


def pick_emojis(text: str, had_profanity: bool = False, score: int = 0) -> str:
    """Choose 2 expressive emojis locally from clip emotion/keywords (no API needed)."""
    low = str(text or "").lower()
    if had_profanity or any(k in low for k in ("goddamn", "annoying", "maldito", "bro", "rabia", "odio", "asco")):
        return "😤 💀"
    if any(k in low for k in ("jaja", "haha", "lmao", "funny", "risa", "gracioso", "chiste")):
        return "😂 💀"
    if any(k in low for k in ("wreck", "crash", "dead", "died", "fail", "choque", "choqué", "muero", "muerto", "perdí", "bumper", "curb")):
        return "💀 😭"
    if any(k in low for k in ("wtf", "omg", "insane", "crazy", "impossible", "locura", "imposible", "increíble", "increible", "no way")):
        return "😱 🔥"
    if any(k in low for k in ("clutch", "win", "gol", "golazo", "epic", "épico", "bestia", "gané", "ganamos")):
        return "🔥 🤯"
    return "🔥 👀" if score >= 70 else "😱 💀"


def wrap_hook_lines(words_list: list[str], max_chars: int = 26) -> list[list[str]]:
    """Split hook words into at most 2 balanced lines."""
    text = " ".join(words_list)
    if len(text) <= max_chars or len(words_list) < 3:
        return [words_list]
    best, best_diff = 1, 999
    for i in range(1, len(words_list)):
        l1 = len(" ".join(words_list[:i]))
        l2 = len(" ".join(words_list[i:]))
        diff = abs(l1 - l2)
        if diff < best_diff:
            best_diff, best = diff, i
    return [words_list[:best], words_list[best:]]


def clean(s: Any) -> str:
    return str(s).replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def build_hook(words, near_words, ctx, keywords, tag, lg, score):
    """Build a Sentence-case hook with 1 UPPERCASE cyan keyword + 2 contextual emojis."""
    src_words = near_words[:8] if near_words else words[:8]
    raw_tokens: list[str] = []
    had_profanity = False
    for w in src_words:
        cw, was_c = censor_word(w[2])
        if was_c:
            had_profanity = True
        if cw.strip():
            raw_tokens.append(cw.strip())
    if not raw_tokens:
        base_title = (ctx or {}).get("title") or f"{tag} highlight"
        raw_tokens = base_title.split()[:7]

    tokens: list[str] = []
    for idx, tok in enumerate(raw_tokens):
        if any(ch.isupper() for ch in tok[1:]) or (tok.isupper() and len(tok) <= 4):
            tokens.append(tok)
        elif idx == 0:
            tokens.append(tok[0].upper() + tok[1:].lower())
        else:
            tokens.append(tok.lower())

    while len(tokens) > 3 and norm_token(tokens[-1]) in STOPWORDS:
        tokens.pop()

    game = ((ctx or {}).get("game") or "").strip()
    if game and len(tokens) <= 6 and game.lower() not in " ".join(tokens).lower():
        prep = "en" if lg == "es" else "in"
        tokens.extend([prep] + game.split()[:2])

    return style_hook(tokens, ctx, keywords, lg, score, had_profanity)


def style_hook(
    tokens: list[str],
    ctx: dict[str, Any] | None,
    keywords: set[str],
    lg: str | None,
    score: int,
    had_profanity: bool,
    hook_keyword: str | None = None,
    emojis_override: list[str] | str | None = None,
    theme: str = "reference_3color",
    censor_enabled: bool = True,
) -> tuple[str, str]:
    """Style a hook: [brackets] or hook_keyword mark cyan UPPERCASE highlight; otherwise best keyword is picked."""
    palette = CAPTION_THEMES.get(theme, CAPTION_THEMES["reference_3color"])
    hi_color = palette["hook_keyword"]

    flagged: set[int] = set()
    toks: list[str] = []
    inside = False
    for raw in tokens:
        t = raw
        if t.startswith("["):
            inside, t = True, t[1:]
        closes = t.endswith("]")
        t = t[:-1] if closes else t
        if t:
            if censor_enabled:
                t, was_c = censor_word(t)
                if was_c:
                    had_profanity = True
            if inside and len(flagged) < 3:
                flagged.add(len(toks))
            toks.append(t)
        if closes:
            inside = False

    tokens = toks
    hi = set(flagged)

    # Support explicit verbatim hook_keyword (from Gemini or in-browser customizer)
    if not hi and hook_keyword:
        hk_norm = norm_token(hook_keyword)
        for i, tok in enumerate(tokens):
            if norm_token(tok) == hk_norm and hk_norm:
                hi.add(i)
                break

    if not hi:
        best_rank, best = -1, None
        for i, tok in enumerate(tokens):
            nt = norm_token(tok)
            if not nt or nt in STOPWORDS:
                continue
            rank = 30 + len(nt) if nt in keywords else (20 + len(nt) if ("*" in tok or nt in EMPHASIS_WORDS) else len(nt))
            if rank > best_rank:
                best_rank, best = rank, i
        hi = {best} if best is not None else set()

    if emojis_override:
        if isinstance(emojis_override, list):
            emojis = " ".join(str(e).strip() for e in emojis_override[:2] if str(e).strip())
        else:
            emojis = str(emojis_override).strip()
    else:
        emojis = pick_emojis(" ".join(tokens) + " " + ((ctx or {}).get("title") or ""), had_profanity, score)

    plain = [t.upper() if i in hi else t for i, t in enumerate(tokens)]
    plain_hook = f"{' '.join(plain)} {emojis}".strip()
    styled: list[str] = []
    pos = 0
    for line in wrap_hook_lines(tokens, max_chars=26):
        parts: list[str] = []
        for tok in line:
            ct = clean(tok)
            parts.append(f"{{\\c{hi_color}}}{ct.upper()}{{\\c{COL_WHITE}}}" if pos in hi else ct)
            pos += 1
        styled.append(" ".join(parts))
    return plain_hook, r"\N".join(styled)


def moment_signals(words, near, keywords, ctx, tag):
    """What kind of moment is this? Read locally from the words around the peak."""
    src = near or words
    text = " ".join(w[2] for w in src)
    prof = any(censor_word(w[2])[1] for w in src)
    scores = {ty: len(p.findall(text)) for ty, p in TYPE_PATTERNS.items()}
    types = [ty for ty, n in sorted(scores.items(), key=lambda kv: -kv[1]) if n > 0]
    m = AMOUNT_RE.search(text)
    amount = m.group(0).strip() if m else ""
    if amount:
        types.insert(0, "money")
    if prof:
        types.insert(1 if types else 0, "rage")
    if "?" in text:
        types.append("question")
    skip = {norm_token(x) for x in (str(ctx.get("author") or "") + " " + str(ctx.get("game") or "") + " " + str(tag)).split()}
    kw = next((w[2].strip(".,!?¿¡") for w in src if norm_token(w[2]) in keywords and norm_token(w[2]) not in skip and len(norm_token(w[2])) >= 3), "")
    return {"types": types, "amount": amount, "kw": kw, "profanity": prof}


def hook_candidates(sig, ctx, tag, lg, seed):
    """Up to 3 open-loop hooks, varied across the detected moment types."""
    lang = lg if lg in HOOKS else "en"
    rng = random.Random(seed)
    vals = {"s": (ctx.get("author") or str(tag).replace("_", " ").title()), "g": ctx.get("game") or "", "amt": sig["amount"], "k": sig["kw"]}
    vals = {k: str(v).replace("{", "").replace("}", "").strip() for k, v in vals.items()}
    out: list[str] = []
    order = sig["types"] + ["default"]
    for ty in order + order:
        pool = [t for t in HOOKS[lang].get(ty, []) if all(vals[f] for f in re.findall(r"\{(\w+)\}", t))]
        pool = [t for t in pool if t.format(**vals) not in out]
        if ty == "money":
            pool = [t for t in pool if "{amt}" in t] or pool
        if pool:
            out.append(rng.choice(pool).format(**vals))
        if len(out) >= 3:
            break
    return out


def hashtags(tag, game, lg, keywords=None, extra_tags: Iterable[str] | None = None) -> str:
    out: list[str] = []
    for t in list(extra_tags or []) + [tag, game] + sorted(keywords or [])[:2]:
        t = "".join(ch for ch in str(t or "") if ch.isalnum()).lower()
        if t and len(t) >= 2 and t not in out:
            out.append(t)
    return " ".join("#" + t for t in out[:4] + ["parati" if lg == "es" else "fyp", "clips"])


def chunk_words(words, max_words: int = 3, max_chars: int = 16, max_gap: float = 0.45):
    """Group words into punchy 2-3 word blocks matching fast short-form clip pacing."""
    chunks, cur = [], []
    for w in words:
        if not str(w[2]).strip():
            continue
        if cur:
            gap = w[0] - cur[-1][1]
            cur_len = sum(len(x[2]) for x in cur) + len(cur) + len(w[2])
            if len(cur) >= max_words or gap > max_gap or (len(cur) >= 2 and cur_len > max_chars):
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def write_ass(
    words,
    hook: str,
    dur: float,
    path: str,
    keywords=None,
    ass_hook: str | None = None,
    yellow_words: Iterable[str] | None = None,
    theme: str = "reference_3color",
    censor_enabled: bool = True,
) -> None:
    """Reference-style ASS: fixed seam hook + upper-gameplay dynamic 3-color captions."""
    keywords_set = set(keywords or ())
    yellow_set = {norm_token(w) for w in (yellow_words or ()) if norm_token(w)}
    palette = CAPTION_THEMES.get(theme, CAPTION_THEMES["reference_3color"])
    base_col = palette["base"]
    act_col = palette["active"]
    emp_col = palette["emphasis"]

    hook_font = "Arial Black" if os.name == "nt" else "DejaVu Sans"
    cap_font = "Impact" if os.name == "nt" else "DejaVu Sans"
    cap_bold = 0 if os.name == "nt" else -1
    cap_size = 108 if os.name == "nt" else 88

    hdr = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 2\nPlayResX: 1080\nPlayResY: 1920\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,"
        "ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Hook,{hook_font},58,{base_col},{base_col},&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,7,2,5,60,60,40,1\n"
        f"Style: Cap,{cap_font},{cap_size},{base_col},{base_col},&H00000000,&H90000000,{cap_bold},0,0,0,100,100,1,0,1,8,3,5,40,40,40,1\n\n"
        "[Events]\nFormat: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )
    ev: list[str] = []
    if ass_hook or hook:
        h_txt = ass_hook if ass_hook else clean(hook)
        ev.append(f"Dialogue: 1,{ass_time(0)},{ass_time(dur)},Hook,,0,0,0,,{{\\an5\\pos(540,720)\\fad(250,0)}}{h_txt}")

    proc = []
    for w in words:
        raw_text = str(w[2])
        if censor_enabled:
            cw, was_c = censor_word(raw_text)
        else:
            cw, was_c = raw_text, False
        emp = is_emphasis_word(cw, keywords_set, censored=was_c, yellow_words=yellow_set)
        proc.append((float(w[0]), float(w[1]), cw.upper(), emp))

    for ch in chunk_words(proc):
        k = len(ch)
        for j in range(k):
            t_start = ch[j][0]
            t_end = ch[j + 1][0] if j + 1 < k else max(ch[j][1], ch[j][0] + 0.12)
            if t_end <= t_start:
                t_end = t_start + 0.08
            parts: list[str] = []
            for m, item in enumerate(ch):
                txt = clean(item[2])
                if item[3]:
                    parts.append(f"{{\\c{emp_col}}}{txt}{{\\c{base_col}}}")
                elif m == j:
                    parts.append(f"{{\\c{act_col}}}{txt}{{\\c{base_col}}}")
                else:
                    parts.append(txt)
            fad = "\\fad(70,0)" if j == 0 else ""
            ev.append(f"Dialogue: 0,{ass_time(t_start)},{ass_time(t_end)},Cap,,0,0,0,,{{\\an5\\pos(540,910){fad}}}{' '.join(parts)}")

    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(hdr + "\n".join(ev) + "\n")
