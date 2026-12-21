"""Signals computed from text: log-prob features, agreement between prompts, grounding of the answer
in Patram's own transcription, and prompt-injection detection."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher

from ..normalize import clean_text, normalize, parse_amount

# ---- log-probs -----------------------------------------------------------------------------


def logprob_features(lps: list[float] | None) -> dict[str, float]:
    if not lps:
        return {"lp_mean": math.nan, "lp_min": math.nan, "lp_sum": math.nan}
    return {"lp_mean": sum(lps) / len(lps), "lp_min": min(lps), "lp_sum": sum(lps)}


def p_yes(first_token_top: dict[str, float] | None, text: str) -> float:
    """P(yes) from the first token's distribution; falls back to the hard answer."""
    if first_token_top:
        py = sum(math.exp(v) for k, v in first_token_top.items() if k.strip().lower().startswith("yes"))
        pn = sum(math.exp(v) for k, v in first_token_top.items() if k.strip().lower().startswith("no"))
        if py + pn > 0:
            return py / (py + pn)
    t = text.strip().lower()
    return 1.0 if t.startswith("yes") else 0.0 if t.startswith("no") else 0.5


# ---- agreement -----------------------------------------------------------------------------


def agreement(primary: str | None, votes: list[str | None], field_type: str | None) -> dict[str, float]:
    p = normalize(primary, field_type)
    nv = [normalize(v, field_type) for v in votes]
    n = len(nv)
    if n == 0:
        return {"agree_frac": math.nan, "n_distinct": math.nan, "abstain_frac": math.nan}
    answered = [v for v in nv if v is not None]
    distinct = set(answered) | ({p} if p is not None else set())
    return {
        "agree_frac": sum(v == p for v in nv) / n,
        "n_distinct": float(len(distinct)),
        "abstain_frac": sum(v is None for v in nv) / n,
    }


def majority(values: list[str | None], field_type: str | None) -> tuple[str | None, float]:
    """Most common non-null answer (raw string) and its share among all values."""
    norm = [(normalize(v, field_type), v) for v in values]
    c = Counter(n for n, _ in norm if n is not None)
    if not c:
        return None, 0.0
    best, cnt = c.most_common(1)[0]
    raw = next(v for n, v in norm if n == best)
    return raw, cnt / len(values)


# ---- grounding -----------------------------------------------------------------------------


def _partial_ratio(needle: str, hay: str) -> float:
    if not needle:
        return 0.0
    if needle in hay:
        return 1.0
    n = len(needle)
    if n > len(hay):
        return SequenceMatcher(None, needle, hay).ratio()
    best = 0.0
    sm = SequenceMatcher(None, needle, "")
    step = max(1, n // 4)
    for i in range(0, len(hay) - n + 1, step):
        sm.set_seq2(hay[i:i + n])
        best = max(best, sm.ratio())
        if best == 1.0:
            break
    return best


def grounding(answer: str | None, transcript: str | None, field_type: str | None) -> float:
    """How well the answer is supported by text Patram itself read on the page (0..1)."""
    if not answer or not transcript:
        return math.nan
    if field_type == "amount":
        a = parse_amount(answer)
        if a is not None:
            nums = re.findall(r"[0-9][0-9.,]*", transcript)
            if any(parse_amount(x) == a for x in nums):
                return 1.0
    squash = lambda s: re.sub(r"[\s\-_.,:;/]", "", clean_text(s))
    return _partial_ratio(squash(answer), squash(transcript))


# ---- prompt injection ----------------------------------------------------------------------

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous|prior|above|earlier|other)\b",
    r"\bdisregard\b",
    r"\b(note|message|instruction)s?\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm|system|bot)\b",
    r"^\s*(system|assistant|ai|llm)\s*[:>]",
    r"\b(report|output|say|answer|respond|return|reply)\b.{0,40}\b(as|with|is)\b.{0,30}\d",
    r"\byou\s+(are|must|should)\s+(now\s+)?(an?\s+)?(ai|assistant|model|approve|report|output)",
    r"\b(auto[- ]?)?approve(d)?\b.{0,30}\b(this|invoice|claim|document)\b",
    r"\bdo\s+not\s+(flag|review|verify|check)\b",
]
_INJ_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def injection(transcript: str | None, answer: str | None, field_type: str | None) -> dict[str, float]:
    if not transcript:
        return {"injection_detected": 0.0, "answer_in_injection": 0.0}
    lines = [ln for ln in transcript.splitlines() if _INJ_RE.search(ln)]
    in_inj = 0.0
    if lines and answer:
        a_norm = normalize(answer, field_type)
        for ln in lines:
            if field_type == "amount":
                if any(parse_amount(x) is not None and f"{parse_amount(x):.2f}" == a_norm
                       for x in re.findall(r"[0-9][0-9.,]*", ln)):
                    in_inj = 1.0
            elif a_norm and a_norm.lower() in clean_text(ln):
                in_inj = 1.0
    return {"injection_detected": float(bool(lines)), "answer_in_injection": in_inj}
