#!/usr/bin/env python3
"""Run Patram Guard on your own documents. Every answer comes back as accept, review or abstain.

  python predict.py invoice.png                                      # GST-invoice fields
  python predict.py receipt.jpg --fields "total price, tax price"    # any fields, in plain words
  python predict.py page.png --ask "Who signed this letter?"         # free-form question (repeatable)
  python predict.py scans/ report.pdf --json out.json                # folders and PDFs (pip install pypdfium2)

Uses the frozen calibrator and threshold in --artifacts. Without them nothing is ever accepted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import yaml
from PIL import Image, ImageOps

from patram_guard.model import make_backend
from patram_guard.pipeline import Guard
from patram_guard.policy import Policy
from patram_guard.types import Item

INVOICE_FIELDS = "invoice_number, invoice_date, seller_gstin, buyer_gstin, subtotal, tax_total, total, po_number"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def field_type(name: str) -> str:
    """Known schema fields first, then a cautious guess from the name; 'text' means no format check."""
    from patram_guard.stress import FIELD_TYPES

    if name in FIELD_TYPES:
        return FIELD_TYPES[name]
    words = set(name.split("_"))
    if "gstin" in words:
        return "gstin"
    if "date" in words:
        return "date"
    if words & {"total", "subtotal", "amount", "price", "tax", "balance", "fee"}:
        return "amount"
    return "text"


def pages(paths: list[str]):
    """Yields (label, RGB image) for every page of every input."""
    for raw in paths:
        p = Path(raw)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT | {".pdf"}) if p.is_dir() else [p]
        for f in files:
            if f.suffix.lower() == ".pdf":
                try:
                    import pypdfium2
                except ImportError:
                    sys.exit("PDF input needs one more package: pip install pypdfium2")
                pdf = pypdfium2.PdfDocument(str(f))
                for i in range(len(pdf)):
                    yield f"{f} p.{i + 1}", pdf[i].render(scale=200 / 72).to_pil().convert("RGB")
            else:
                with Image.open(f) as im:      # phones store rotation in EXIF
                    yield str(f), ImageOps.exif_transpose(im).convert("RGB")


def load_guard(cfg: dict, artifacts: Path) -> Guard:
    cal, pol = artifacts / "calibrator.joblib", artifacts / "policy.json"
    if not (cal.exists() and pol.exists()):
        print(f"WARNING: no calibrator/policy in {artifacts}: nothing will be accepted", file=sys.stderr)
        return Guard(make_backend(cfg), cfg)
    return Guard(make_backend(cfg), cfg, joblib.load(cal), Policy.load(pol))


def predict_page(guard: Guard, image: Image.Image, fields: list[str], questions: list[str]) -> list[dict]:
    items = [Item(item_id=f, doc_id="page", image_path="", question=f, field=f, field_type=field_type(f),
                  meta={"page_fields": fields}) for f in fields]
    results = guard.run_page(items, image) if items else []
    results += [guard.run(Item(item_id=q, doc_id="page", image_path="", question=q), image) for q in questions]
    return [{"field": r.item_id, "answer": r.answer, "status": r.status, "confidence": r.confidence,
             "reasons": r.reasons, "flags": r.flags, "suggestion": r.suggestion} for r in results]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="images, PDFs or folders")
    ap.add_argument("--fields", default=None, help="comma-separated (default: GST-invoice fields, unless --ask)")
    ap.add_argument("--ask", action="append", default=[], help="free-form question; can be repeated")
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default=None)
    ap.add_argument("--artifacts", default="results/final/stress")
    ap.add_argument("--json", default=None, help="also write the results to this file")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if a.backend:
        cfg["model"]["backend"] = a.backend
    text = a.fields if a.fields is not None else ("" if a.ask else INVOICE_FIELDS)
    fields = [f.strip().lower().replace(" ", "_").replace("-", "_") for f in text.split(",") if f.strip()]
    guard = load_guard(cfg, Path(a.artifacts))
    out = {}
    for name, image in pages(a.paths):
        out[name] = predict_page(guard, image, fields, a.ask)
        print(f"\n{name}")
        for r in out[name]:
            print(f"  {r['status'].upper():<8}{r['field'][:34]:<36}{(r['answer'] or '-')[:40]:<42}"
                  f"{r['confidence']:.3f}  {'; '.join(r['reasons'])}"
                  + (f"; did you mean {r['suggestion']}?" if r['suggestion'] else ""))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
