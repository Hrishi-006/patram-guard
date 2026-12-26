"""Answer normalisation and matching. Getting this right matters: a sloppy normaliser creates
fake 'errors' (or hides real ones) and distorts every number we report."""

from __future__ import annotations

import html
import re
import unicodedata
from datetime import date, datetime

_ABSTAIN_PATTERNS = [
    r"\bi\s*(do\s*not|don'?t|dont)\s*know\b",
    r"\bnot\s+(present|available|found|visible|mentioned|shown|given|provided|specified|legible|readable)\b",
    r"\b(cannot|can'?t|unable to)\s+(be\s+)?(read|determine|find|see|identify|answer|tell)\b",
    r"\b(unclear|illegible|unreadable)\b",
    r"\bno\s+(such|information|answer)\b",
    # Patram 1.5's own wording: "The document does not contain ... The field is present but blank."
    r"\b(does|do|did)(\s+not|n't)\s+(contain|include|show|mention|provide|specify|state|have|appear|list)\b",
    r"\b(is|are|was|left|but)\s+blank\b",
    r"<illegible",                         # Patram's marker for text it cannot read
    r"^\s*(n/?a|none|null|unknown|-+)\s*\.?\s*$",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)


def is_abstention(text: str | None) -> bool:
    if text is None:
        return True
    t = text.strip()
    return t == "" or bool(_ABSTAIN_RE.search(t))


def strip_markup(text: str | None) -> str:
    """Patram's OCR writes tables as HTML and graphics as <img alt="..."/>. Return plain lines, one per row."""
    if not text:
        return ""
    t = re.sub(r"<img[^>]*?alt=[\"']([^\"']*)[\"'][^>]*>", r" \1 ", text, flags=re.IGNORECASE)
    t = re.sub(r"<\s*(br|/tr|/p|/div|/li|/h[1-6]|/table)\b[^>]*>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(r"</?[a-zA-Z][^>]*>", " ", t)
    return re.sub(r"[ \t]+", " ", html.unescape(t)).strip()


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = s.strip().strip("\"'`").strip()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".;,")
    return s.lower()


_CURRENCY_RE = re.compile(r"(₹|rs\.?|inr|rp\.?|\$|usd)", re.IGNORECASE)


def parse_amount(s: str) -> float | None:
    """Handles 1,23,456.00 (Indian), 1,234,567.89, 45.500 / 45,500 (thousands), 12,50 (decimal)."""
    if s is None:
        return None
    t = _CURRENCY_RE.sub("", str(s)).replace(" ", "").replace("/-", "").strip()
    t = t.rstrip(".")
    neg = t.startswith("-") or (t.startswith("(") and t.endswith(")"))
    t = t.strip("-()")
    if not t or not re.fullmatch(r"[0-9.,]+", t):
        return None
    if "," in t and "." in t:
        dec = "." if t.rfind(".") > t.rfind(",") else ","
        thou = "," if dec == "." else "."
        t = t.replace(thou, "").replace(dec, ".")
    elif "," in t or "." in t:
        sep = "," if "," in t else "."
        parts = t.split(sep)
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            t = t.replace(sep, "")              # thousands separators
        else:
            t = t.replace(sep, ".")             # decimal separator
    try:
        v = round(float(t), 2)
    except ValueError:
        return None
    return -v if neg else v


_DATE_FORMATS = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
    "%Y-%m-%d", "%Y/%m/%d",
    "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%B-%Y", "%d-%b-%y", "%d %b, %Y", "%d %B, %Y",
    "%b %d, %Y", "%B %d, %Y", "%d%b%Y",
]


def parse_date(s: str) -> date | None:
    """Indian convention: day first when ambiguous."""
    if s is None:
        return None
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", str(s).strip(), flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(t, fmt).date()
        except ValueError:
            continue
    return None


def normalize(value: str | None, field_type: str | None = None) -> str | None:
    if value is None or is_abstention(value):
        return None
    if field_type == "amount":
        v = parse_amount(value)
        return f"{v:.2f}" if v is not None else clean_text(value)
    if field_type == "date":
        d = parse_date(value)
        return d.isoformat() if d else clean_text(value)
    if field_type in {"gstin", "pan", "ifsc", "pin", "phone", "id"}:
        t = re.sub(r"[\s\-]", "", unicodedata.normalize("NFKC", str(value))).upper()
        if field_type == "phone":
            t = re.sub(r"^(\+91|0091|91(?=\d{10}$)|0(?=\d{10}$))", "", t)
        return t
    return clean_text(value)


_NUMERIC_LIKE = re.compile(r"^\s*(₹|rs\.?|inr|\$|usd)?\s*-?[0-9][0-9.,]*\s*(/-)?\s*$", re.IGNORECASE)


def is_match(pred: str | None, golds: list[str], field_type: str | None = None) -> bool:
    p = normalize(pred, field_type)
    if p is None:
        return False
    if any(p == normalize(g, field_type) for g in golds):
        return True
    # free-form QA: "$1,000" and "1000" are the same answer (only when both sides are plain numbers)
    if field_type is None and _NUMERIC_LIKE.match(str(pred)):
        a = parse_amount(pred)
        return a is not None and any(_NUMERIC_LIKE.match(str(g)) and parse_amount(g) == a for g in golds)
    return False


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str | None, golds: list[str], tau: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA metric) for one item."""
    if not golds:
        return 0.0
    p = clean_text(pred) if pred and not is_abstention(pred) else ""
    best = 0.0
    for g in golds:
        g2 = clean_text(g)
        if not p and not g2:
            return 1.0
        nl = _levenshtein(p, g2) / max(len(p), len(g2), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best
