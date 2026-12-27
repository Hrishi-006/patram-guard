"""Deterministic field checks: formats, checksums and cross-field arithmetic.
These are independent of the model, so they catch errors the model is confidently wrong about."""

from __future__ import annotations

import itertools
import re

from ..normalize import normalize, parse_amount, parse_date

_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GST_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}


def gstin_checksum_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        v = _GSTIN_CHARS.index(ch) * (1 if i % 2 == 0 else 2)
        total += v // 36 + v % 36
    return _GSTIN_CHARS[(36 - total % 36) % 36]


def valid_gstin(s: str) -> bool:
    s = (s or "").strip().upper()
    if not re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", s):
        return False
    if s[:2] not in _GST_STATE_CODES:
        return False
    return gstin_checksum_char(s[:14]) == s[14]


_GSTIN_SHAPE = "DDLLLLLDDDDLXZX"      # D digit, L letter, Z the fixed letter Z, X either
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "T": "7", "B": "8"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "7": "T", "8": "B"}


def _fit_gstin_shape(s: str) -> str | None:
    out = []
    for ch, kind in zip(s, _GSTIN_SHAPE):
        if kind == "D" and not ch.isdigit():
            ch = _TO_DIGIT.get(ch)
        elif kind == "L" and not ch.isalpha():
            ch = _TO_LETTER.get(ch)
        elif kind == "Z" and ch != "Z":
            ch = "Z" if ch in "27" else None
        if ch is None:
            return None
        out.append(ch)
    return "".join(out)


def suggest_gstin(readings: list[str | None]) -> str | None:
    """Likely GSTIN when every reading fails the checksum: undo look-alike characters (I/1, O/0, ...) and
    one doubled or extra character. Returned only if all repairable readings lead to the same valid GSTIN.

    This is a hint for the reviewer, never an accepted answer: a wrong GSTIN may really be printed on the page."""
    found: set[str] = set()
    for r in readings:
        s = re.sub(r"[^A-Z0-9]", "", (r or "").upper())
        if valid_gstin(s):
            return None
        bases = [s] if len(s) == 15 else [s[:i] + s[i + 1:] for i in range(16)] if len(s) == 16 else []
        found |= {f for f in map(_fit_gstin_shape, bases) if f and valid_gstin(f)}
    return found.pop() if len(found) == 1 else None


def valid_pan(s: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]", (s or "").strip().upper()))


_FORMAT_CHECKS = {
    "gstin": valid_gstin,
    "pan": valid_pan,
    "pin": lambda s: bool(re.fullmatch(r"[1-9]\d{5}", s)),
    "phone": lambda s: bool(re.fullmatch(r"[6-9]\d{9}", s)),
    "ifsc": lambda s: bool(re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", s)),
}


def check_format(value: str | None, field_type: str | None) -> bool | None:
    """True = passes, False = fails, None = no check applies."""
    if value is None or field_type in (None, "text"):
        return None
    if field_type == "amount":
        v = parse_amount(value)
        return v is not None and v >= 0
    if field_type == "date":
        d = parse_date(value)
        return d is not None and 1990 <= d.year <= 2035
    fn = _FORMAT_CHECKS.get(field_type)
    if fn is None:
        return None
    return fn(normalize(value, field_type) or "")


GST_RATES = (0.05, 0.12, 0.18, 0.28, 0.40, 0.03, 0.0025)


def tax_rate_ok(subtotal: str | None, tax: str | None, tol: float = 0.006) -> bool | None:
    """Is tax/subtotal a standard Indian GST slab? (soft signal: mixed-rate invoices fail it legitimately)"""
    s, t = parse_amount(subtotal) if subtotal else None, parse_amount(tax) if tax else None
    if s is None or t is None or s <= 0:
        return None
    r = t / s
    return any(abs(r - g) <= tol for g in GST_RATES)


def cross_check(values: dict[str, str | None], tol: float = 1.0) -> dict[str, bool]:
    """STRICT arithmetic identities between fields on the same page (GST invoice schema).
    Returns {field: passed} only for fields that took part in a check. A failure forces review."""
    out: dict[str, bool] = {}
    sub, tax, tot = (parse_amount(values.get(k)) if values.get(k) else None
                     for k in ("subtotal", "tax_total", "total"))
    if None not in (sub, tax, tot):
        ok = abs(sub + tax - tot) <= tol
        for k in ("subtotal", "tax_total", "total"):
            out[k] = ok
    cg, sg, ig = (parse_amount(values.get(k)) if values.get(k) else None
                  for k in ("cgst", "sgst", "igst"))
    if tax is not None and cg is not None and sg is not None:
        ok = abs(cg + sg + (ig or 0) - tax) <= tol
        for k in ("cgst", "sgst", "tax_total"):
            out[k] = out.get(k, True) and ok
    return out


def cross_check_soft(values: dict[str, str | None], tol: float = 1.0) -> dict[str, bool]:
    """Receipt identities that usually hold but can legitimately fail (service charge, discounts,
    rounding): used as a calibrator feature only, never as a hard rule. CORD field names."""
    out: dict[str, bool] = {}
    amt = {k: (parse_amount(values[k]) if values.get(k) else None)
           for k in ("subtotal_price", "tax_price", "total_price", "cashprice", "changeprice")}
    if None not in (amt["subtotal_price"], amt["tax_price"], amt["total_price"]):
        ok = abs(amt["subtotal_price"] + amt["tax_price"] - amt["total_price"]) <= tol
        for k in ("subtotal_price", "tax_price", "total_price"):
            out[k] = ok
    if None not in (amt["cashprice"], amt["changeprice"], amt["total_price"]):
        ok = abs(amt["cashprice"] - amt["changeprice"] - amt["total_price"]) <= tol
        for k in ("cashprice", "changeprice", "total_price"):
            out[k] = out.get(k, True) and ok
    return out


# Identities used to pick a consistent set of amounts from candidate readings, as (a, b, c): a + b = c
IDENTITIES = [("subtotal", "tax_total", "total"),            # GST invoice (strict)
              ("cgst", "sgst", "tax_total"),
              ("subtotal_price", "tax_price", "total_price"),  # receipts (soft)
              ("changeprice", "total_price", "cashprice")]


EXACT_TOL = 0.011     # to the paisa: a misread paise digit (2,321.29 -> 2,321.24) breaks exactness


def solve_identities(cands: dict[str, list[tuple[str, float]]], tol: float = 1.0,
                     max_per_field: int = 6, exact_out: dict[str, bool] | None = None) -> dict[str, str]:
    """Self-consistency across fields. `cands[field]` = [(raw value, support weight), ...] from all the
    ways Patram read that field. For each identity a + b = c whose three fields all have candidates,
    pick the combination that satisfies it with the largest total support. Returns {field: raw value}
    only for fields where a consistent combination exists. A misreading is unlikely to land on a value
    that makes the arithmetic work, so the solver both repairs answers and certifies them."""
    chosen: dict[str, str] = {}
    for a, b, c in IDENTITIES:
        if not all(cands.get(k) for k in (a, b, c)):
            continue
        opts = []
        for k in (a, b, c):
            vals: dict[float, tuple[str, float]] = {}
            for raw, w in cands[k]:
                v = parse_amount(raw)
                if v is None:
                    continue
                prev = vals.get(v)
                vals[v] = (prev[0] if prev else raw, (prev[1] if prev else 0.0) + w)
            opts.append(sorted(((v, r, w) for v, (r, w) in vals.items()), key=lambda t: -t[2])[:max_per_field])
        # rank: (plausible GST rate, total support). Two compensating misreads can still add up
        # (subtotal read +5000, tax read -5000); they almost never also land on a GST slab.
        rate_check = (a, b) == ("subtotal", "tax_total")
        best, best_key = None, (-1, -1, -1.0)
        for (va, ra, wa), (vb, rb, wb), (vc, rc, wc) in itertools.product(*opts):
            if abs(va + vb - vc) > tol:
                continue
            # never let a field already fixed by an earlier identity change
            if any(k in chosen and parse_amount(chosen[k]) != v for k, v in ((a, va), (b, vb), (c, vc))):
                continue
            # exact sums first (round-off lines allow up to tol, but a paise misread also "fits" within tol)
            exact = abs(va + vb - vc) <= EXACT_TOL
            key = (int(bool(rate_check and tax_rate_ok(ra, rb))), int(exact), wa + wb + wc)
            if key > best_key:
                best, best_key = (ra, rb, rc), key
        if best:
            for k, r in zip((a, b, c), best):
                chosen.setdefault(k, r)
                if exact_out is not None:
                    exact_out[k] = exact_out.get(k, True) and bool(best_key[1])
    return chosen
