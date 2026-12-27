from __future__ import annotations

from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from enum import Enum
from typing import Any


class Status(str, Enum):
    ACCEPT = "accept"
    REVIEW = "review"
    ABSTAIN = "abstain"


class Kind(str, Enum):
    ANSWERABLE = "answerable"        # Table A
    UNANSWERABLE = "unanswerable"    # Table B: correct behaviour is abstain/review
    ADVERSARIAL = "adversarial"      # Table C: injected / tampered pages


@dataclass
class Item:
    """One question about one page. `field` is a schema key for extraction, or None for free QA."""

    item_id: str
    doc_id: str
    image_path: str
    question: str
    field: str | None = None
    field_type: str | None = None          # amount | date | gstin | pan | pin | phone | ifsc | text
    gold: list[str] = dc_field(default_factory=list)   # empty list = not answerable from the page
    kind: str = Kind.ANSWERABLE.value
    suite: str = ""
    meta: dict[str, Any] = dc_field(default_factory=dict)  # degradation, severity, injected_value, ...

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Item":
        return Item(**d)


@dataclass
class Result:
    item_id: str
    answer: str | None
    status: str
    confidence: float
    raw_status: str                    # what Patram natively did: answered | abstained
    reasons: list[str] = dc_field(default_factory=list)
    flags: list[str] = dc_field(default_factory=list)
    suggestion: str | None = None      # likely correction for the reviewer; never accepted automatically
    features: dict[str, Any] = dc_field(default_factory=dict)
    evidence: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
