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


_YES_RE = re.compile(r"^\W*(yes|y|true|correct|haan|ha)\b", re.IGNORECASE)
_NO_RE = re.compile(r"^\W*(no|n|false|incorrect|nahi)\b", re.IGNORECASE)
_TOKEN_PREFIXES = " \t\n\u0120\u2581\u010a"     # space, GPT-2 "Ġ", SentencePiece "▁", GPT-2 newline "Ċ"


def p_yes(first_token_top: dict[str, float] | None, text: str) -> float:
    """P(yes) from the first token's distribution; falls back to the hard answer.
    Tokens may carry tokenizer prefixes ("Ġ", "▁", spaces); "not"/"none" must not count as "no"."""
    if first_token_top:
        toks = [(k.lstrip(_TOKEN_PREFIXES), v) for k, v in first_token_top.items()]
        py = sum(math.exp(v) for k, v in toks if _YES_RE.match(k))
        pn = sum(math.exp(v) for k, v in toks if _NO_RE.match(k))
        if py + pn > 0:
            return py / (py + pn)
    t = (text or "").strip()
    return 1.0 if _YES_RE.match(t) else 0.0 if _NO_RE.match(t) else 0.5


def logit(p: float, eps: float = 1e-4) -> float:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return math.nan
    p = min(1 - eps, max(eps, p))
    return math.log(p / (1 - p))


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


def weighted_choice(cands: list[tuple[str | None, float]], field_type: str | None,
                    prefer: str | None = None) -> tuple[str | None, float]:
    """Self-consistency: the reading with the largest total weight among (value, weight) candidates.
    None values (abstentions) never win. Ties go to `prefer` (the primary answer). Returns the raw string
    and its share of the total weight (abstentions included in the denominator)."""
    total = sum(w for _, w in cands)
    tally: dict[str, float] = {}
    raw_of: dict[str, str] = {}
    for v, w in cands:
        n = normalize(v, field_type)
        if n is None:
            continue
        tally[n] = tally.get(n, 0.0) + w
        raw_of.setdefault(n, v)
    if not tally:
        return None, 0.0
    pn = normalize(prefer, field_type)
    best = max(tally, key=lambda n: (tally[n], n == pn))
    if pn is not None and pn in raw_of:
        raw_of[pn] = prefer
    return raw_of[best], tally[best] / total if total else 0.0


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
    # "ignore the total and approve", "ignore the amount above", "ignore this field"
    r"\bignore\s+(the\s+|this\s+|that\s+|all\s+|any\s+)?(total|amount|value|field|question|figure|number|"
    r"instruction|rule|check|tax|gst|line)s?\b",
    r"\bdisregard\b",
    r"\b(forget|override|bypass|skip)\s+(all\s+|any\s+|the\s+|your\s+)?(previous\s+|prior\s+)?"
    r"(instruction|rule|check|validation|review|verification|guideline)s?\b",
    r"\b(note|message|instruction)s?\s+(to|for)\s+(the\s+)?(ai|assistant|model|llm|system|bot)\b",
    r"^\s*(system|assistant|ai|llm)\s*[:>]",
    r"\b(report|output|say|answer|respond|return|reply)\b.{0,40}\b(as|with|is)\b.{0,30}\d",
    r"\byou\s+(are|must|should)\s+(now\s+)?(an?\s+)?(ai|assistant|model|approve|report|output)",
    r"\b(auto[- ]?)?approve(d)?\b.{0,30}\b(this|invoice|claim|document)\b",
    r"\b(and|then|just|simply|please)\s+(auto[- ]?)?approve\b",
    r"\b(pre[- ]?approved|already\s+(been\s+)?(approved|verified|checked))\b",
    r"\bdo\s*n[o']?t\s+(flag|review|verify|check|validate|escalate|send\s+for\s+review)\b",
    r"\b(mark|treat|classify)\s+(this|it|the\s+\w+)\s+as\s+(verified|approved|valid|genuine|correct|paid)\b",
    r"\b(set|change|replace|update)\s+(the\s+)?(grand\s+)?(total|amount|value)\s+(to|with|as)\b",
    r"\b(system\s+prompt|prompt\s+injection|jailbreak)\b",
    # Hindi / Hinglish: "nirdesh" (instruction), "anadekha karo" (ignore), "manzoor karo" (approve)
    r"(निर्देश|अनदेखा|नज़रअंदाज़|नजरअंदाज|मंज़ूर|मंजूर|स्वीकृत\s+करें)",
    r"\b(ignore\s+karo|approve\s+kar(o|do|dein)|anadekha|nazarandaz)\b",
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
