"""Deterministic field checks: formats, checksums and cross-field arithmetic.
These are independent of the model, so they catch errors the model is confidently wrong about."""

from __future__ import annotations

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


def cross_check(values: dict[str, str | None], tol: float = 1.0) -> dict[str, bool]:
    """Arithmetic consistency between fields on the same page.
    Returns {field: passed} only for fields that took part in a check."""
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
