"""Benchmark test data must never reach calibration, and predict.py must be safe on unseen documents."""

import json
import sys
import types

import pytest
from PIL import Image

import predict
from patram_guard import datasets as D
from patram_guard.model import MockBackend
from patram_guard.pipeline import Guard


def _receipt(total):
    return {"image": Image.new("RGB", (30, 30), "white"),
            "ground_truth": json.dumps({"gt_parse": {"total": [{"x": "1"}, {"total_price": total}], "sub_total": {}}})}


@pytest.fixture
def cord(monkeypatch, tmp_path):
    data = {"validation": [_receipt("10.000")] * 3, "test": [_receipt("20.000")] * 3}
    fake = types.SimpleNamespace(load_dataset=lambda hf_id, split, revision=None: data[split])
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setattr(D, "CACHE", tmp_path)


def test_cord_test_split_never_calibrates(cord):
    items = D.load_cord(limit=2, calib_limit=3)
    side = {it.doc_id: D.item_split(it, 1234, 0.5) for it in items}
    assert sum(v == "calib" for v in side.values()) == 3 and sum(v == "test" for v in side.values()) == 2
    assert all((s == "test") == d.startswith("cord-test-") for d, s in side.items())
    assert [it.gold for it in items if it.field == "total_price"][0] == ["10.000"]
    with pytest.raises(ValueError):
        D.load_cord(split="test", calib_split="test")


def test_predict_accepts_nothing_without_a_certified_policy():
    guard = Guard(MockBackend(), {"signals": {}, "policy": {}})
    rows = predict.predict_page(guard, Image.new("RGB", (400, 500), "white"), ["total"], ["Who signed this?"])
    assert [r["field"] for r in rows] == ["total", "Who signed this?"]
    assert all(r["status"] != "accept" for r in rows)


def test_field_type_guess():
    assert predict.field_type("total") == "amount" and predict.field_type("due_date") == "date"
    assert predict.field_type("supplier_gstin") == "gstin" and predict.field_type("candidate_name") == "text"


@pytest.mark.parametrize("raw,want", [(":9,000", "9,000"), ("*110000", "110000"), ("-", None), ("", None), (["5", "6"], "5")])
def test_cord_label_cleanup(raw, want):
    assert D._cord_value({"total": {"changeprice": raw}}, "total", "changeprice") == want
