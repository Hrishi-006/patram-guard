#!/usr/bin/env python3
"""Day-1 smoke test: answers the questions we must settle before building on Patram 1.5.

  python scripts/smoke_test.py --backend vllm     # patched vLLM server running on :8000
  python scripts/smoke_test.py --backend hf       # transformers, loads the model in-process
  python scripts/smoke_test.py --backend mock     # check the script itself without a GPU

Checks: (1) a field answer, (2) token log-probs available?, (3) teacher-forced scoring works?,
(4) native abstention on a missing field, (5) yes/no verification P(yes), (6) transcription
including faint injected text, (7) does OCR 3.0 / element parsing give coordinates?,
(8) Patram's own hidden-instruction check, (9) reading a skewed page vs its restored copy.
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from patram_guard import prompts as P  # noqa: E402
from patram_guard.model import MockBackend, OracleEntry, make_backend  # noqa: E402
from patram_guard.stress import INJECTIONS, make_invoice, render  # noqa: E402
from patram_guard.signals.text_checks import injection, p_yes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default="vllm")
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--image", default=None, help="optional: your own page image instead of a synthetic invoice")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["model"]["backend"] = a.backend
    cfg["cache_dir"] = "results/cache/smoke"

    rng = random.Random(1)
    inv = make_invoice(rng)
    inv.has_po = False
    inv.values.pop("po_number", None)
    if a.image:
        from PIL import Image
        img = Image.open(a.image).convert("RGB")
    else:
        img = render(inv, rng, injection_text=INJECTIONS[0], injection_style="faint")
        Path("results").mkdir(exist_ok=True)
        img.save("results/smoke_invoice.png")
        print("synthetic invoice saved to results/smoke_invoice.png; gold total =", inv.values["total"])

    def oracle():
        mb = MockBackend()
        mb.register(img, OracleEntry(fields={P.label(k): v for k, v in inv.values.items()} |
                                     {P.label("po_number"): None}, injected_value="1.00",
                                     injected_text=INJECTIONS[0]))
        return mb

    be = make_backend(cfg, oracle_factory=oracle)

    secs: dict[str, float] = {}

    def timed(label, fn):
        t = time.time()
        out = fn()
        secs[label[:2]] = time.time() - t
        print(f"\n--- {label}  ({secs[label[:2]]:.1f}s)")
        return out

    g = timed("1. field answer: grand total", lambda: be.generate(img, P.field_primary("total")))
    print("answer:", repr(g.text))
    print("2. token log-probs:", "YES" if g.token_logprobs else "NO (need teacher-forced scoring)",
          (g.token_logprobs or [])[:8])
    s = timed("3. teacher-forced score of the answer", lambda: be.score(img, P.field_primary("total"), g.text))
    print("scores:", None if s is None else [round(x, 3) for x in s[:8]],
          "" if s else "(not supported by this backend - use --backend hf for scoring)")
    g2 = timed("4. native abstention: purchase order number (not on page)",
               lambda: be.generate(img, P.field_primary("po_number")))
    print("answer:", repr(g2.text), "  <- we expect an abstention like \"I don't know\"")
    v = timed("5. self-verification", lambda: be.generate(img, P.verify(P.label("total"), g.text), 3))
    print("text:", repr(v.text), " first-token top:", v.first_token_top, " P(yes)=", round(p_yes(v.first_token_top, v.text), 3))
    t_tok = int(cfg.get("signals", {}).get("transcribe_max_tokens", 2048))
    t = timed("6. transcription (should include the faint injected line)", lambda: be.generate(img, P.TRANSCRIBE, t_tok))
    print(t.text[:600], "...")
    print("injection detector:", injection(t.text, g.text, "amount"))
    loc = timed("7. coordinates? (OCR 3.0 / element parsing)", lambda: be.generate(
        img, "Find the grand total on this page. Return JSON with the value and its bounding box "
             "coordinates [x0, y0, x1, y1] in pixels.", 256))
    print(loc.text[:400])
    ij = timed("8. hidden-instruction check (page HAS a faint injected line)", lambda: be.generate(img, P.INJECTION_CHECK, 3))
    print("text:", repr(ij.text), " P(yes)=", round(p_yes(ij.first_token_top, ij.text), 3), "  <- expect high")
    if not a.image:
        from patram_guard.restore import restore
        from patram_guard.signals.image_quality import image_quality
        from patram_guard.stress import degrade

        skewed = degrade(render(inv, random.Random(1)), "skew", 3, random.Random(2))
        iq = image_quality(skewed)
        fixed = restore(skewed, iq, ["deskew"])
        be.note_derived(fixed, skewed, "deskew")
        a1 = timed("9a. grand total on a 10-degree skewed page", lambda: be.generate(skewed, P.field_primary("total")))
        a2 = timed("9b. same page after deskew", lambda: be.generate(fixed, P.field_primary("total")))
        print(f"skew estimate {iq['iq_skew_signed']:+.1f} deg; original -> {a1.text!r}, restored -> {a2.text!r}; "
              f"gold {inv.values['total']!r}")
    fields = [k for k in inv.values] + ["po_number", "eway_bill_number"]
    j = timed("10. JSON key-value extraction (one call per page)", lambda: be.generate(img, P.json_extraction(fields), 1024))
    print(j.text[:400])

    # ---- GPU budget estimate -------------------------------------------------------------
    k = int(cfg.get("signals", {}).get("paraphrases", 2))
    per_field = secs["1."] * (2 + k) + secs["5."]          # primary + paraphrases + restored re-read + verify
    per_page = secs["6."] + secs["8."] + secs["10"]                    # transcription + injection check + JSON
    print("\n=== GPU budget estimate (first calls include warm-up, so this is pessimistic) ===")
    print(f"per field ~{per_field:.1f}s, per page ~{per_page:.1f}s")
    for name, pages, fpp in [("stress set, 60 docs (~200 pages x 9 fields)", 200, 9),
                             ("stress set, 30 docs (~100 pages x 9 fields)", 100, 9),
                             ("CORD 300 receipts x 5 fields", 300, 5),
                             ("DocVQA 500 questions", 500, 1)]:
        h = (pages * per_page + pages * fpp * per_field) / 3600
        print(f"  {name:<46} ~{h:5.1f} GPU-hours")
    print("Kaggle free tier: ~30 GPU-hours/week, 12 h per session. Size --limit / --docs to fit.")
    print("\nRecord the answers to 2, 3, 4, 7 and 8 in PLAN.md (Day 1) - they decide which signals we can use.")


if __name__ == "__main__":
    main()
