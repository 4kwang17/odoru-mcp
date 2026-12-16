"""Find a model's bundled readme / terms-of-use files and quote clauses about AI use,
redistribution, video use, credit, modification and commercial use.

Keyword match + quote only. This is NOT legal advice and makes no judgement;
the user must read the full terms (and the PMX comment) themselves.
"""

from __future__ import annotations

import re
from pathlib import Path

TEXT_EXT = {".txt", ".md", ".rtf", ".html", ".htm", ".log", ".csv", ""}
NAME_HINT = re.compile(r"(read|readme|りどみ|はじめ|規約|利用|terms|license|licence|使用|注意|說明|说明|사용|約款|kiyaku)", re.I)

CATEGORIES: dict[str, list[str]] = {
    "ai": ["AI", "ＡＩ", "人工知能", "機械学習", "学習", "生成", "NovelAI", "Stable Diffusion", "画像生成",
           "machine learning", "generative", "dataset", "训练", "人工智能", "生成式", "인공지능", "학습"],
    "redistribution": ["再配布", "二次配布", "配布", "redistribut", "re-distribut", "转载", "二次分发", "재배포", "配布禁止"],
    "video": ["動画", "配信", "ニコニコ", "YouTube", "TikTok", "MV", "video", "stream", "视频", "直播", "영상", "방송"],
    "content_limits": ["R-18", "R18", "R-15", "成人", "アダルト", "暴力", "グロ", "政治", "宗教", "誹謗", "中傷",
                       "sexual", "violence", "political", "religio", "性的", "政治的"],
    "credit": ["クレジット", "表記", "記載", "credit", "attribution", "著作", "署名", "크레딧"],
    "modification": ["改造", "改変", "modif", "edit", "修改", "개조"],
    "commercial": ["商用", "営利", "commercial", "収益", "販売", "商业", "상업"],
}
ENCODINGS = ["cp932", "gb18030", "euc-kr", "euc-jp", "big5", "latin-1"]


def _score(txt: str, enc: str) -> float:
    """Lower is more plausible. Legacy CJK codecs decode each other's bytes without errors, so wrong guesses are
    caught by what they produce: half-width katakana / private-use runs (GBK read as cp932) and hanja-heavy
    "Korean" (GBK read as EUC-KR) count against a decoding; kana for the Japanese codecs and Hangul for EUC-KR
    count for it."""
    bad = kana = hangul = ideo = 0
    for c in txt:
        o = ord(c)
        if c == "\ufffd" or (o < 32 and c not in "\r\n\t") or 0xE000 <= o <= 0xF8FF or 0xFF61 <= o <= 0xFF9F:
            bad += 1
        elif 0x3041 <= o <= 0x30FA:
            kana += 1
        elif 0xAC00 <= o <= 0xD7A3:
            hangul += 1
        elif 0x4E00 <= o <= 0x9FFF:
            ideo += 1
    if enc in ("cp932", "euc-jp"):
        bad -= 0.5 * kana
    elif enc == "euc-kr":
        bad += ideo - 0.5 * hangul
    elif enc == "latin-1":
        bad += 0.5 * len(txt)
    return bad / max(len(txt), 1)


def _decode(raw: bytes) -> tuple[str, str]:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace"), "utf-16"
    if raw.count(b"\x00") > len(raw) // 8:  # BOM-less UTF-16 (legacy CJK and UTF-8 text never contain NULs)
        try:
            return raw.decode("utf-16-le"), "utf-16-le"
        except UnicodeDecodeError:
            pass
    try:  # strict UTF-8 almost never succeeds on legacy-encoded CJK text
        return raw.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        pass
    best = None
    for enc in ENCODINGS:
        try:
            txt = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        score = _score(txt, enc)
        if best is None or score < best[2]:
            best = (txt, enc, score)
    if best is None:
        return raw.decode("utf-8", errors="replace"), "utf-8 (lossy)"
    return best[0], best[1]


def _candidates(model_path: Path) -> list[Path]:
    seen, out = set(), []
    dirs = [model_path.parent]
    if model_path.parent.parent != model_path.parent:
        dirs.append(model_path.parent.parent)
    for d in dirs:
        try:
            files = sorted(p for p in d.iterdir() if p.is_file())
        except OSError:
            continue
        for p in files:
            if p.suffix.lower() in TEXT_EXT and p.stat().st_size < 2_000_000 and p not in seen:
                if d == model_path.parent or NAME_HINT.search(p.name):
                    seen.add(p)
                    out.append(p)
    return out


def _clauses(text: str) -> list[str]:
    parts = re.split(r"(?:\r?\n)+|(?<=[。．！？!?])", text)
    return [p.strip(" \t　・-*#>") for p in parts if p and p.strip()]


def _match(clause: str, kw: str) -> bool:
    if kw in ("AI", "MV"):
        return re.search(rf"(?<![A-Za-z]){kw}(?![A-Za-z])", clause) is not None
    if kw == "学習":
        return "学習" in clause and "学習帳" not in clause
    return kw.lower() in clause.lower()


def scan_text(text: str, source: str) -> list[dict]:
    hits = []
    for clause in _clauses(text):
        cats = [c for c, kws in CATEGORIES.items() if any(_match(clause, k) for k in kws)]
        if cats:
            hits.append({"source": source, "categories": cats, "quote": clause[:300]})
    return hits


def scan_model_terms(model_path: str | Path, pmx_comment: str | None = None, max_quotes: int = 60) -> dict:
    model_path = Path(model_path)
    files = _candidates(model_path)
    hits: list[dict] = []
    scanned = []
    if pmx_comment:
        hits += scan_text(pmx_comment, "PMX comment")
        scanned.append({"file": "PMX comment", "encoding": "utf-16 (pmx)", "chars": len(pmx_comment)})
    for p in files:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        txt, enc = _decode(raw)
        scanned.append({"file": str(p), "encoding": enc, "chars": len(txt)})
        hits += scan_text(txt, p.name)
    by_cat: dict[str, int] = {}
    for h in hits:
        for c in h["categories"]:
            by_cat[c] = by_cat.get(c, 0) + 1
    return {
        "files_scanned": scanned,
        "mentions": by_cat,
        "mentions_ai": by_cat.get("ai", 0) > 0,
        "quotes": hits[:max_quotes],
        "truncated": len(hits) > max_quotes,
        "note": "Keyword matches only, quoted verbatim. Not legal advice and no judgement is made: read the full "
                "terms. Many JP/CN modelers forbid AI-related use, R-18/violent/political content or redistribution. "
                "No terms file found does NOT mean anything is allowed.",
    }
