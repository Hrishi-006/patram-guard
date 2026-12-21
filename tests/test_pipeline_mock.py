"""End-to-end plumbing test with the mock model: build a small stress set, collect, fit, report."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_mock(tmp_path):
    from patram_guard.stress import build

    items = build(tmp_path / "stress", n_docs=24, seed=3, variants_per_doc=2)
    kinds = {it.kind for it in items}
    assert {"answerable", "unanswerable"} <= kinds

    cfg = yaml.safe_load(open(ROOT / "configs/eval.yaml"))
    cfg["suites"]["stress"]["path"] = str(tmp_path / "stress/items.jsonl")
    cfg["policy"]["risk_target"] = 0.05     # small set: a 1% bound is not reachable with ~200 calib items
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, str(ROOT / "eval.py"), "all", "--config", str(cfg_path),
                          "--backend", "mock", "--suites", "stress", "--run", "pytest"],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "OURS_guard" in out.stdout
    run = tmp_path / "results/runs/pytest"
    rep = json.loads((run / "report.json").read_text())
    assert rep["tables"]["overall"]["n"] > 0
    lines = (run / "test_results.jsonl").read_text().splitlines()
    statuses = {json.loads(l)["status"] for l in lines}
    assert statuses <= {"accept", "review", "abstain"}
    assert (run / "risk_coverage.png").exists()
