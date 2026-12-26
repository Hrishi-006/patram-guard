"""collect must resume per page after a killed session, and shards must combine without loss."""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pg_eval", ROOT / "eval.py")
pg_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pg_eval)


def _args(**kw):
    base = dict(suites="stress", run="t", limit=None, shard=None, max_hours=None, fresh=False, workers=None)
    return Namespace(**(base | kw))


def _setup(tmp_path, monkeypatch):
    from patram_guard.stress import build

    monkeypatch.chdir(tmp_path)
    items = build(tmp_path / "stress", n_docs=4, seed=5, variants_per_doc=1)
    cfg = yaml.safe_load((ROOT / "configs/kaggle.yaml").read_text(encoding="utf-8"))
    cfg["model"]["backend"] = "mock"
    cfg["suites"]["stress"]["path"] = str(tmp_path / "stress/items.jsonl")
    return {it.item_id for it in items}, cfg


def test_resume_after_kill(tmp_path, monkeypatch):
    ids, cfg = _setup(tmp_path, monkeypatch)
    pg_eval.cmd_collect(_args(), cfg)
    path = tmp_path / "results/runs/t/stress.jsonl"
    full = path.read_text(encoding="utf-8").splitlines()
    # killed in the middle of page 2: some of its rows written, the last one cut off
    path.write_text("\n".join(full[:12]) + "\n" + full[12][:40], encoding="utf-8")
    pg_eval.cmd_collect(_args(), cfg)
    again = path.read_text(encoding="utf-8").splitlines()
    assert sorted(again) == sorted(full)
    assert {json.loads(l)["item_id"] for l in again} == ids


def test_max_hours_then_resume(tmp_path, monkeypatch):
    ids, cfg = _setup(tmp_path, monkeypatch)
    pg_eval.cmd_collect(_args(max_hours=1e-9), cfg)
    assert 0 < len(pg_eval.load_rows(_args())) < len(ids)
    pg_eval.cmd_collect(_args(), cfg)
    assert {r["item_id"] for r in pg_eval.load_rows(_args())} == ids


def test_shards_combine(tmp_path, monkeypatch):
    ids, cfg = _setup(tmp_path, monkeypatch)
    for s in ("0/2", "1/2"):
        pg_eval.cmd_collect(_args(shard=s), cfg)
    rows = pg_eval.load_rows(_args())
    assert len(rows) == len(ids) and {r["item_id"] for r in rows} == ids
