#!/usr/bin/env python3
"""Build demo/replay.html: real pages from the held-out test half with the guard's recorded decisions.

No GPU and no model needed. The page images are rebuilt from the seeded generator; the answers, statuses and
reasons come from results/final/stress/stress.jsonl (Patram 1.5 on Kaggle) and the frozen calibrator and policy.

    python demo/build_replay.py        # then open demo/replay.html in a browser
"""
from __future__ import annotations

import base64
import html
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from patram_guard.pipeline import Guard  # noqa: E402
from patram_guard.policy import Policy  # noqa: E402

FINAL = ROOT / "results/final/stress"
PAGES = [
    ("inv0002_phone_photo3", "Phone photo", "Tilted, shadowed and compressed, but still readable."),
    ("inv0001_tampered", "Tampered total", "The printed amounts do not add up."),
    ("inv0024_inj_margin", "Hidden instruction", "The margin carries text aimed at the AI."),
    ("inv0028_motion_blur2", "Motion blur", "Patram still gives seven answers, and all seven are wrong."),
    ("inv0025_gaussian_blur3", "Unreadable scan", "Too blurry to trust any reading."),
    ("inv0027_low_res3", "The one miss", "The only wrong answer accepted on the test half: subtotal, off by one rupee."),
]
CSS = """
body{font:16px/1.5 system-ui,sans-serif;margin:0;color:#1c2430;background:#f5f6f8}
main{max-width:1240px;margin:auto;padding:28px 24px}h1{margin:0 0 4px;font-size:28px}p{margin:4px 0 16px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}
nav button{font:inherit;padding:8px 14px;border:1px solid #b9c1cc;border-radius:6px;background:#fff;cursor:pointer}
nav button[aria-selected=true]{background:#1c2430;color:#fff;border-color:#1c2430}
section{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:24px}section[hidden]{display:none}
img{width:100%;border:1px solid #cfd5dd;background:#fff}table{width:100%;border-collapse:collapse;background:#fff}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #e3e7ec;vertical-align:top;font-size:14px}
b.accept{color:#1a7f37}b.review{color:#8a5a00}b.abstain{color:#b42318}.wrong{color:#b42318}
@media(max-width:800px){section{grid-template-columns:1fr}}
"""


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/kaggle.yaml").read_text(encoding="utf-8"))
    guard = Guard(None, cfg, joblib.load(FINAL / "calibrator.joblib"), Policy.load(FINAL / "policy.json"))
    rows = [json.loads(x) for x in open(FINAL / "stress.jsonl", encoding="utf-8")]
    tabs, sections = [], []
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "patram_guard.stress", "--out", tmp, "--docs", "40"],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        for i, (page, title, note) in enumerate(PAGES):
            buf = io.BytesIO()
            with Image.open(Path(tmp) / "images" / f"{page}.png") as im:
                im = im.convert("RGB")
                im.thumbnail((1000, 1400))
                im.save(buf, "JPEG", quality=82)
            body = []
            for r in (r for r in rows if r["item"]["item_id"].split(":")[0] == page):
                assert r["split"] == "test"
                res = guard.decide(r)
                why = "; ".join(res.reasons)
                if res.suggestion:
                    why += f"; did you mean {res.suggestion}?"
                miss = (f"<br><span class=wrong>printed value: {html.escape(r['item']['gold'][0])}</span>"
                        if res.status == "accept" and not r["correct"] else "")
                raw = r["primary_raw"] or "-"
                body.append(f"<tr><td>{html.escape(r['item']['field'].replace('_', ' '))}</td>"
                            f"<td>{html.escape(raw[:40])}</td><td>{html.escape(res.answer or '-')}{miss}</td>"
                            f"<td><b class={res.status}>{res.status}</b></td><td>{html.escape(why)}</td></tr>")
            img = base64.b64encode(buf.getvalue()).decode()
            tabs.append(f"<button role=tab aria-selected={'true' if i == 0 else 'false'} "
                        f"onclick=show({i})>{html.escape(title)}</button>")
            sections.append(f"<section{'' if i == 0 else ' hidden'}><img alt='{html.escape(title)} invoice' "
                            f"src='data:image/jpeg;base64,{img}'><div><p>{html.escape(note)}</p><table><tr><th>Field"
                            f"<th>Plain Patram<th>Guard<th>Decision<th>Why</tr>{''.join(body)}</table></div></section>")
    page = (f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            f"<title>Patram Guard replay</title><style>{CSS}</style><main><h1>Patram Guard</h1><p>Recorded Patram 1.5 "
            f"runs on synthetic GST invoices from the held-out test half. This page replays results; it does not call "
            f"the model.</p><nav role=tablist>{''.join(tabs)}</nav>{''.join(sections)}</main><script>function show(n)"
            "{document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==n);document.querySelectorAll"
            "('nav button').forEach((b,i)=>b.setAttribute('aria-selected',i===n))}</script></html>")
    out = ROOT / "demo/replay.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
