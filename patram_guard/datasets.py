"""Loaders that turn public benchmarks and our stress set into `Item`s, plus the calib/test split.

Licences (check before publishing results; listed in README):
  CORD v2  - CC-BY-4.0 (naver-clova-ix/cord-v2)
  DocVQA   - lmms-lab-encoder/DocVQA (the mirror's card says Apache-2.0; the original DocVQA terms are for
             research use). Validation split only: test answers are hidden.

Benchmark test data is never used to fit anything: CORD is calibrated on its validation split and scored on
its test split. The stress set and DocVQA validation are divided by document id instead.
"""

from __future__ import annotations

import hashlib
import json
import re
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


def _cord_value(gt: dict, sec: str, key: str) -> str | None:
    block = gt.get(sec)
    if isinstance(block, list):                       # a few receipts annotate a section as a list
        block = next((x for x in block if isinstance(x, dict) and x.get(key)), None)
    val = block.get(key) if isinstance(block, dict) else None
    if isinstance(val, list):
        val = val[0] if val else None
    val = re.sub(r"^[\s:*]+", "", str(val or "")).strip()   # stray symbols: ":9,000", "*110000"
    return None if val in ("", "-") else val                # "-" is printed when there is no value


def load_cord(hf_id: str = "naver-clova-ix/cord-v2", split: str = "test", limit: int | None = 100,
              calib_split: str = "validation", calib_limit: int | None = 100, revision: str | None = None) -> list[Item]:
    """Receipts from `calib_split` fit the calibrator and threshold; receipts from `split` are only scored."""
    from datasets import load_dataset

    if calib_split == split:
        raise ValueError("CORD: calibration and test must be different official splits")
    items: list[Item] = []
    page_fields = list(CORD_FIELDS.values())
    for hf_split, side, n in ((calib_split, "calib", calib_limit), (split, "test", limit)):
        for i, ex in enumerate(load_dataset(hf_id, split=hf_split, revision=revision)):
            if n is not None and i >= n:
                break
            gt = json.loads(ex["ground_truth"])["gt_parse"]
            doc_id = f"cord-{hf_split}-{i}"
            path = _save_image(ex["image"], "cord", doc_id)
            for (sec, key), name in CORD_FIELDS.items():
                val = _cord_value(gt, sec, key)
                items.append(Item(item_id=f"{doc_id}:{name}", doc_id=doc_id, image_path=path,
                                  question=f"What is the {name.replace('_', ' ')}?", field=name,
                                  field_type="amount", gold=[val] if val else [],
                                  kind=Kind.ANSWERABLE.value if val else Kind.UNANSWERABLE.value, suite="cord",
                                  meta={"page_fields": page_fields, "degradation": "none", "severity": 0,
                                        "split": side}))
    return items


def load_docvqa(hf_id: str = "lmms-lab-encoder/DocVQA", config: str = "DocVQA", split: str = "validation",
                limit: int | None = 500, revision: str | None = None) -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset(hf_id, config, split=split, revision=revision, streaming=True)   # full set is ~10 GB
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
        return load_cord(s["hf_id"], s.get("split", "test"), limit or s.get("limit"),
                         s.get("calib_split", "validation"), limit or s.get("calib_limit"), s.get("revision"))
    if name == "docvqa":
        return load_docvqa(s["hf_id"], s.get("config", "DocVQA"), s.get("split", "validation"),
                           limit or s.get("limit"), s.get("revision"))
    raise ValueError(f"unknown suite {name}")


def item_split(item: Item, seed: int, calib_fraction: float) -> str:
    """Official benchmark splits win; otherwise split by document id."""
    return item.meta.get("split") or split_of(item.doc_id, seed, calib_fraction)


def split_of(doc_id: str, seed: int, calib_fraction: float) -> str:
    """Deterministic split by document id: every variant/question of a page lands on the same side."""
    h = int(hashlib.sha256(f"{seed}:{doc_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "calib" if h < calib_fraction else "test"
