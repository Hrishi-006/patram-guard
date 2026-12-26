"""Loaders that turn public benchmarks and our stress set into `Item`s, plus the calib/test split.

Licences (check before publishing results; listed in README):
  CORD v2  - CC-BY-4.0 (naver-clova-ix/cord-v2)
  DocVQA   - research use; validation split only (test answers are hidden). TODO(D1): verify HF id/licence.
  SROIE / FUNSD - TODO: verify licences before adding.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .types import Item, Kind

CACHE = Path("data/cache")


def load_stress(path: str = "data/stress/items.jsonl", limit: int | None = None) -> list[Item]:
    with open(path, encoding="utf-8") as fh:
        items = [Item.from_dict(json.loads(l)) for l in fh]
    return items[:limit] if limit else items


def _save_image(img, suite: str, key: str) -> str:
    d = CACHE / suite
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{key}.png"
    if not p.exists():
        img.convert("RGB").save(p)
    return str(p)


CORD_FIELDS = {  # gt_parse path -> our field name
    ("total", "total_price"): "total_price",
    ("sub_total", "subtotal_price"): "subtotal_price",
    ("sub_total", "tax_price"): "tax_price",
    ("total", "cashprice"): "cashprice",
    ("total", "changeprice"): "changeprice",
}


def load_cord(hf_id: str = "naver-clova-ix/cord-v2", split: str = "test", limit: int | None = 300) -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset(hf_id, split=split)
    items: list[Item] = []
    page_fields = list(CORD_FIELDS.values())
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        gt = json.loads(ex["ground_truth"])["gt_parse"]
        doc_id = f"cord-{split}-{i}"
        path = _save_image(ex["image"], "cord", doc_id)
        for (sec, key), name in CORD_FIELDS.items():
            val = (gt.get(sec) or {}).get(key) if isinstance(gt.get(sec), dict) else None
            if isinstance(val, list):
                val = val[0] if val else None
            gold = [str(val)] if val not in (None, "") else []
            items.append(Item(item_id=f"{doc_id}:{name}", doc_id=doc_id, image_path=path,
                              question=f"What is the {name.replace('_', ' ')}?", field=name, field_type="amount",
                              gold=gold, kind=Kind.ANSWERABLE.value if gold else Kind.UNANSWERABLE.value,
                              suite="cord", meta={"page_fields": page_fields, "degradation": "none", "severity": 0}))
    return items


def load_docvqa(hf_id: str = "lmms-lab/DocVQA", config: str = "DocVQA", split: str = "validation",
                limit: int | None = 500) -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset(hf_id, config, split=split)
    items = []
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        doc_id = f"docvqa-{ex.get('docId', i)}"
        qid = ex.get("questionId", i)
        path = _save_image(ex["image"], "docvqa", doc_id)   # one file per page: page-level calls are shared
        items.append(Item(item_id=f"docvqa:{qid}", doc_id=doc_id, image_path=path, question=ex["question"],
                          gold=list(ex.get("answers") or []), kind=Kind.ANSWERABLE.value, suite="docvqa",
                          meta={"degradation": "none", "severity": 0}))
    return items


def load_suite(name: str, cfg: dict, limit: int | None = None) -> list[Item]:
    s = cfg["suites"][name]
    if name == "stress" or "path" in s:          # any JSONL of Items (own stress sets, judges' sets)
        return load_stress(s["path"], limit)
    if name == "cord":
        return load_cord(s["hf_id"], s.get("split", "test"), limit or s.get("limit"))
    if name == "docvqa":
        return load_docvqa(s["hf_id"], s.get("config", "DocVQA"), s.get("split", "validation"),
                           limit or s.get("limit"))
    raise ValueError(f"unknown suite {name}")


def split_of(doc_id: str, seed: int, calib_fraction: float) -> str:
    """Deterministic split by document id: every variant/question of a page lands on the same side."""
    h = int(hashlib.sha256(f"{seed}:{doc_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "calib" if h < calib_fraction else "test"
