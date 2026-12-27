"""Gradio demo: upload a document page, get each field with accept / review / abstain and the reasons.

    pip install -e ".[demo]"
    python demo/app.py            # frozen guard in results/final/stress; --run NAME uses results/runs/NAME
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import yaml  # noqa: E402

from patram_guard.model import make_backend  # noqa: E402
from patram_guard.pipeline import Guard  # noqa: E402
from patram_guard.policy import Policy  # noqa: E402
from patram_guard.stress import FIELD_TYPES  # noqa: E402
from patram_guard.types import Item  # noqa: E402

COLORS = {"accept": "#1a7f37", "review": "#b58100", "abstain": "#cf222e"}


def build_guard(cfg_path: str, run: str) -> Guard:
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    d = Path("results/final/stress") if run == "final" else Path("results/runs") / run
    cal = joblib.load(d / "calibrator.joblib") if (d / "calibrator.joblib").exists() else None
    pol = Policy.load(d / "policy.json") if (d / "policy.json").exists() else None
    return Guard(make_backend(cfg), cfg, cal, pol)


def main():
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--run", default="final")
    a = ap.parse_args()
    guard = build_guard(a.config, a.run)

    def analyse(image, fields_text, question):
        if image is None:
            return "<p>Upload a page first.</p>"
        image = image.convert("RGB")
        fields = [f.strip() for f in (fields_text or "").split(",") if f.strip()]
        items = [Item(item_id=f, doc_id="demo", image_path="", question=f, field=f,
                      field_type=FIELD_TYPES.get(f, "text"), meta={"page_fields": fields}) for f in fields]
        if question and question.strip():
            items.append(Item(item_id="question", doc_id="demo", image_path="", question=question.strip()))
        rows = []
        fields_items = [it for it in items if it.field]
        qa_items = [it for it in items if not it.field]
        # fields of one page are read together: shared page calls + arithmetic cross-checks between fields
        results = guard.run_page(fields_items, image) + [guard.run(it, image) for it in qa_items]
        for it, r in zip(fields_items + qa_items, results):
            c = COLORS[r.status]
            rows.append(f"<tr><td><b>{html.escape(it.field or it.question)}</b></td>"
                        f"<td>{html.escape(r.answer or '—')}</td>"
                        f"<td style='color:{c};font-weight:700'>{r.status.upper()}</td>"
                        f"<td>{r.confidence:.3f}</td><td>{html.escape('; '.join(r.reasons + r.flags + ([f'did you mean {r.suggestion}?'] if r.suggestion else [])))}</td></tr>")
        return ("<table style='width:100%'><tr><th>field</th><th>answer</th><th>status</th>"
                "<th>P(correct)</th><th>why</th></tr>" + "".join(rows) + "</table>")

    with gr.Blocks(title="Patram Guard - zero silent errors") as ui:
        gr.Markdown("## Patram Guard\nEvery answer comes back as **accept**, **review** or **abstain**, with reasons.")
        with gr.Row():
            img = gr.Image(type="pil", label="document page")
            with gr.Column():
                fields = gr.Textbox(label="fields (comma separated)",
                                    value="invoice_number, invoice_date, seller_gstin, subtotal, tax_total, total, po_number")
                q = gr.Textbox(label="or ask a question")
                btn = gr.Button("Read with Patram")
        out = gr.HTML()
        btn.click(analyse, [img, fields, q], out)
    ui.launch()


if __name__ == "__main__":
    main()
