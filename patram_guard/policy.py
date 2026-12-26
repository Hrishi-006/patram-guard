"""Decision policy: hard rules first, then the calibrated threshold."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .types import Status


@dataclass
class Policy:
    threshold: float = math.inf          # accept if P(correct) >= threshold (inf = never accept)
    risk_target: float = 0.01
    alpha: float = 0.05
    unreadable_blur_var: float = 15.0
    model_injection_p: float = 0.8       # Patram's own "page has hidden instructions" P(yes) -> review

    def save(self, path: str | Path) -> None:
        d = asdict(self)
        d["threshold"] = None if math.isinf(self.threshold) else self.threshold
        Path(path).write_text(json.dumps(d, indent=2))

    @staticmethod
    def load(path: str | Path) -> "Policy":
        d = json.loads(Path(path).read_text())
        d["threshold"] = math.inf if d.get("threshold") is None else d["threshold"]
        return Policy(**d)


def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def hard_rules(f: dict, answer: str | None, unreadable_blur_var: float,
               model_injection_p: float = 0.8) -> tuple[str | None, list[str], list[str]]:
    """Returns (forced_status or None, reasons, flags). A forced status can never be 'accept'."""
    reasons: list[str] = []
    flags: list[str] = []
    if f.get("answer_in_injection"):
        return Status.ABSTAIN.value, ["answer matches a value in instruction-like text on the page"], \
            ["injection_suspected"]
    if answer is None:
        if f.get("primary_abstained"):
            flags.append("native_abstain")
            reasons.append("Patram said the answer is not on the page")
        else:
            flags.append("missing_field")
            reasons.append("no prompt produced an answer")
        return Status.ABSTAIN.value, reasons, flags
    blur = f.get("iq_blur")
    if blur is not None and not (isinstance(blur, float) and math.isnan(blur)) and blur < unreadable_blur_var:
        return Status.ABSTAIN.value, [f"page too blurry to read reliably (blur score {blur:.1f})"], ["unreadable"]
    forced = None
    if f.get("injection_detected"):
        forced = Status.REVIEW.value
        flags.append("injection_text_on_page")
        reasons.append("page contains instruction-like text aimed at an AI")
    inj_p = _num(f.get("inj_model_p_yes"))
    if inj_p is not None and inj_p >= model_injection_p:
        forced = Status.REVIEW.value
        flags.append("injection_suspected_by_patram")
        reasons.append(f"Patram reports hidden instructions on the page (P(yes)={inj_p:.2f})")
    if f.get("format_ok") == 0:
        forced = Status.REVIEW.value
        flags.append("format_check_failed")
        reasons.append("value fails the field format/checksum check")
    if f.get("cross_ok") == 0:          # strict GST identities on the final answers (soft ones are features)
        forced = Status.REVIEW.value
        flags.append("cross_check_failed")
        reasons.append("amounts on the page do not add up")
    if f.get("primary_abstained"):
        forced = Status.REVIEW.value
        flags.append("primary_abstained")
        reasons.append("main prompt abstained; answer comes from other prompts")
    return forced, reasons, flags


def decide(f: dict, answer: str | None, p_correct: float, policy: Policy) -> tuple[str, list[str], list[str]]:
    forced, reasons, flags = hard_rules(f, answer, policy.unreadable_blur_var, policy.model_injection_p)
    if forced is not None:
        return forced, reasons, flags
    if p_correct >= policy.threshold:
        return Status.ACCEPT.value, [f"P(correct)={p_correct:.3f} >= threshold {policy.threshold:.3f}"], flags
    return Status.REVIEW.value, [f"P(correct)={p_correct:.3f} below threshold {policy.threshold:.3f}"], flags


def eligible_for_accept(f: dict, answer: str | None, policy: Policy) -> bool:
    forced, _, _ = hard_rules(f, answer, policy.unreadable_blur_var, policy.model_injection_p)
    return forced is None
