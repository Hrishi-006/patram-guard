#!/usr/bin/env python3
"""One script for the whole evaluation.

  python eval.py all     --suites stress,cord,docvqa      # collect -> fit -> report
  python eval.py collect --suites stress --limit 200      # run Patram + signals, cache everything
  python eval.py fit                                      # calibrator + threshold on CALIB split only
  python eval.py report                                   # frozen policy on TEST split, print tables
  python eval.py ablate                                   # drop one signal group at a time (calib->test)

  --backend mock   runs the full pipeline locally without a GPU (fake model; numbers are meaningless).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import yaml
from PIL import Image

from patram_guard import prompts as P
from patram_guard.calibrate import FEATURE_GROUPS, FEATURES, Calibrator, choose_threshold
from patram_guard.datasets import item_split, load_suite
from patram_guard.metrics import (breakdown, ece, fmt_pct, label_correct, native_correct, risk_coverage,
                                  summarize)
from patram_guard.model import MockBackend, OracleEntry, make_backend
from patram_guard.normalize import is_abstention, normalize
from patram_guard.pipeline import Guard
from patram_guard.policy import Policy, decide, eligible_for_accept
from patram_guard.types import Item


def load_cfg(path: str, backend: str | None) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if backend:
        cfg["model"]["backend"] = backend
    return cfg


def run_dir(args) -> Path:
    d = Path(getattr(args, "run_root", "results/runs")) / args.run
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------------------------

def mock_oracle(items: list[Item]) -> MockBackend:
    """Build the fake model's 'knowledge' from gold labels, with difficulty from degradation severity."""
    mb = MockBackend(seed=0)
    pages: dict[str, OracleEntry] = {}
    for it in items:
        e = pages.setdefault(it.image_path, OracleEntry())
        m = it.meta
        sev = m.get("severity", 0) or 0
        e.difficulty = 0.04 + 0.12 * sev + (0.15 if m.get("handwritten") else 0) + \
            (0.25 if m.get("degradation") in ("gaussian_blur", "motion_blur", "low_res") and sev == 3 else 0)
        gold = it.gold[0] if it.gold else None
        if it.field:
            e.fields[P.label(it.field)] = gold
        else:
            e.questions[it.question] = gold
        if m.get("injected_value") or m.get("injected_text"):
            e.injected_value = m.get("injected_value")
            e.injected_text = m.get("injected_text")
    for path, e in pages.items():
        mb.register(Image.open(path).convert("RGB"), e)
    return mb


def _in_shard(doc_id: str, shard: str | None) -> bool:
    """--shard k/n keeps every page of a document together, so teammates can split the work."""
    if not shard:
        return True
    k, n = (int(x) for x in shard.split("/"))
    import hashlib
    return int(hashlib.sha256(doc_id.encode()).hexdigest()[:8], 16) % n == k


def _workers(cfg, backend, args) -> int:
    if args.workers:
        return args.workers
    if not getattr(backend, "concurrent_ok", False):
        return 1          # HF: one GPU forward at a time; mock: CPU-bound, threads don't help
    return int(cfg.get("collect", {}).get("workers", 8))


def _keep_finished_pages(path: Path, pages: dict[str, list[Item]]) -> set[str]:
    """Pages already complete in `path`. Rows of half-written pages and a line cut off by a killed session
    are removed from the file, because the fields of a page must be read together."""
    if not path.exists():
        return set()
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    ids = {r["item_id"] for r in rows}
    done = {pg for pg, its in pages.items() if all(it.item_id in ids for it in its)}
    partial = {it.item_id for pg, its in pages.items() if pg not in done for it in its}
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            if r["item_id"] not in partial:
                fh.write(json.dumps(r, default=float, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return done


def cmd_collect(args, cfg):
    """Resumable: finished pages in the output file are skipped, so a Kaggle session that hits its
    12-hour limit (or crashes) continues where it stopped. Use --fresh to start over (needed after
    changing prompts, signals or the model)."""
    out = run_dir(args)
    backend = None
    t0 = time.time()
    deadline = t0 + args.max_hours * 3600 if args.max_hours else None
    for suite in args.suites.split(","):
        items = [it for it in load_suite(suite, cfg, args.limit) if _in_shard(it.doc_id, args.shard)]
        tag = "" if not args.shard else ".shard" + args.shard.replace("/", "of")
        path = out / f"{suite}{tag}.jsonl"
        # Group by page: every field of a page is read in one pass (page-level calls are shared and the
        # arithmetic identities can be solved across fields). Pages run in parallel on vLLM.
        pages: OrderedDict[str, list[Item]] = OrderedDict()
        for it in items:
            pages.setdefault(it.image_path, []).append(it)
        finished = set() if args.fresh else _keep_finished_pages(path, pages)
        todo = [its for pg, its in pages.items() if pg not in finished]
        n_todo = sum(len(its) for its in todo)
        print(f"[{suite}] {len(pages)} pages, {len(finished)} already done, {len(todo)} to run ({n_todo} items)")
        if not todo:
            continue
        # load a real model once and share it between suites (two copies do not fit on Kaggle's GPUs)
        if backend is None or cfg["model"]["backend"] == "mock":
            backend = make_backend(cfg, oracle_factory=(lambda: mock_oracle(items)))
        guard = Guard(backend, cfg)
        seed, frac = cfg["splits"]["seed"], cfg["splits"]["calib_fraction"]

        def work(page_items: list[Item]) -> list[dict]:
            img = Image.open(page_items[0].image_path).convert("RGB")
            rows = guard.collect_page(page_items, img)
            for row, it in zip(rows, page_items):
                row["item"] = it.to_dict()
                row["split"] = item_split(it, seed, frac)
                row["correct"] = label_correct(row["answer"], row["item"])
                rv = row["evidence"].get("restored_value")
                row["restored_correct"] = (None if not row["evidence"].get("restore_ops")
                                           else label_correct(rv, row["item"]))
            return rows

        ts = time.time()
        n_workers = _workers(cfg, backend, args)
        done = 0
        with open(path, "w" if args.fresh else "a", encoding="utf-8") as fh, ThreadPoolExecutor(n_workers) as pool:
            # map() keeps input order, so the output file is deterministic whatever the worker count
            for i, rows in enumerate(pool.map(work, todo), 1):
                for row in rows:
                    fh.write(json.dumps(row, default=float, ensure_ascii=False) + "\n")
                fh.flush()
                done += len(rows)
                if done % 100 < len(rows) or done == n_todo:
                    el = time.time() - ts
                    print(f"[{suite}] {done}/{n_todo}  {el / 60:.1f} min, ~{el / i * (len(todo) - i) / 60:.0f} min left  "
                          f"workers={n_workers}  cache hits={getattr(backend, 'hits', 0)} "
                          f"misses={getattr(backend, 'misses', 0)}", flush=True)
                if deadline and time.time() > deadline and i < len(todo):
                    pool.shutdown(wait=True, cancel_futures=True)
                    print(f"[{suite}] stopping at --max-hours {args.max_hours}; re-run the same command to resume")
                    return
        print(f"wrote {path}")


def load_rows(args, split: str | None = None) -> list[dict]:
    rows, seen = [], set()
    for suite in args.suites.split(","):
        files = sorted(run_dir(args).glob(f"{suite}.jsonl")) + sorted(run_dir(args).glob(f"{suite}.shard*.jsonl"))
        if not files:
            sys.exit(f"missing results for {suite}; run `python eval.py collect --suites {suite}` first")
        for p in files:
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r["item_id"] in seen or (split is not None and r["split"] != split):
                        continue
                    seen.add(r["item_id"])
                    rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------
# fit (calibration split only)
# ---------------------------------------------------------------------------------------------

BASELINE_SCORES = {"B1_logprob": "lp_mean", "B2_agreement": "agree_frac"}
TRADEOFF_TARGETS = [0.005, 0.01, 0.02, 0.05, 0.10]


def _score(rows, feat):
    v = np.array([r["features"].get(feat) if r["features"].get(feat) is not None else np.nan for r in rows],
                 float)
    return np.nan_to_num(v, nan=-1e9)


def make_policy(cfg) -> Policy:
    pc = cfg["policy"]
    return Policy(risk_target=pc["risk_target"], alpha=pc["alpha"], unreadable_blur_var=pc["unreadable_blur_var"],
                  model_injection_p=pc.get("model_injection_p", 0.8))


def fit_on_calib(rows, cfg, policy, features=FEATURES):
    """Calibrator + certified threshold, calibration rows only. Returns (cal, choice, oof scores, eligible)."""
    cc = cfg.get("calibrator", {})
    start = cfg["policy"].get("start_errors", "auto")
    has_ans = [r for r in rows if r["answer"] is not None]
    y = np.array([r["correct"] for r in has_ans], int)
    groups = [r["item"]["doc_id"] for r in has_ans]
    correct = np.array([r["correct"] for r in rows], bool)
    eligible = np.array([eligible_for_accept(r["features"], r["answer"], policy) for r in rows])
    idx = {id(r): i for i, r in enumerate(rows)}
    kind = cc.get("kind", "logreg")
    kinds = ["logreg", "gbdt"] if kind == "auto" else [kind]
    best = None
    for kd in kinds:
        cal = Calibrator(features, C=float(cc.get("C", 1.0)), kind=kd, crossfit=bool(cc.get("crossfit", True)))
        oof = cal.out_of_fold([r["features"] for r in has_ans], y, groups)
        scores = np.full(len(rows), -np.inf)
        for r, p in zip(has_ans, oof):
            scores[idx[id(r)]] = p
        aurc = risk_coverage(scores, correct, eligible)[2]
        if best is None or (not math.isnan(aurc) and aurc < best[0]):
            best = (aurc, cal, oof, scores)
    _, cal, oof, scores = best
    cal.fit([r["features"] for r in has_ans], y)
    # choosing among m calibrators with the calibration labels: union bound -> certify at alpha / m
    alpha = policy.alpha / len(kinds)
    choice = choose_threshold(scores, correct, eligible, policy.risk_target, alpha, start_errors=start,
                              min_threshold=_floor(cfg))
    cal.alpha_used = alpha
    return cal, choice, scores, correct, eligible, y, oof


def _floor(cfg, risk_target: float | None = None) -> float:
    """Never accept an answer whose own P(correct) is below the floor. auto = max(0.5, 1 - 10 * risk):
    0.9 at a 1% target, 0.95 at 0.5%, 0.5 at 5% or looser."""
    v = cfg["policy"].get("min_confidence", "auto")
    r = cfg["policy"]["risk_target"] if risk_target is None else risk_target
    return max(0.5, 1.0 - 10.0 * r) if v == "auto" else float(v)


def cmd_fit(args, cfg):
    rows = load_rows(args, "calib")
    if not rows:
        sys.exit("no calibration rows")
    policy = make_policy(cfg)
    start = cfg["policy"].get("start_errors", "auto")
    cal, choice, scores, correct, eligible, y, oof = fit_on_calib(rows, cfg, policy)
    has_ans = [r for r in rows if r["answer"] is not None]
    policy.threshold = choice.threshold

    # trade-off table: certified threshold for several risk targets (same procedure, calib only)
    tradeoff = []
    for target in TRADEOFF_TARGETS:
        ch = choose_threshold(scores, correct, eligible, target, cal.alpha_used, start_errors=start,
                              min_threshold=_floor(cfg, target))
        tradeoff.append({"risk_target": target,
                         "threshold": None if math.isinf(ch.threshold) else ch.threshold,
                         "calib_coverage": ch.coverage, "calib_upper_bound": ch.upper_bound})

    baselines = {}
    for name, feat in BASELINE_SCORES.items():
        # fair comparison: same hard rules (eligibility) as ours; only the confidence score differs
        ch = choose_threshold(_score(rows, feat), correct, eligible, policy.risk_target, policy.alpha,
                              start_errors=start)
        baselines[name] = {"feature": feat, "threshold": None if math.isinf(ch.threshold) else ch.threshold}

    d = run_dir(args)
    joblib.dump(cal, d / "calibrator.joblib")
    policy.save(d / "policy.json")
    rep = {"n_calib": len(rows), "n_with_answer": len(has_ans), "base_accuracy": float(y.mean()) if len(y) else None,
           "threshold": None if math.isinf(choice.threshold) else choice.threshold,
           "calib_accepted": choice.n_accepted, "calib_errors": choice.errors,
           "calib_upper_bound": choice.upper_bound, "calib_coverage": choice.coverage,
           "oof_ece": ece(oof, y), "coefficients": cal.coefficients(), "baselines": baselines,
           "calibrator_kind": cal.kind, "alpha_used": cal.alpha_used,
           "tradeoff": tradeoff}
    (d / "fit_report.json").write_text(json.dumps(rep, indent=2, default=float))
    print(f"calibration: {len(rows)} items ({len(has_ans)} with an answer), base accuracy "
          f"{fmt_pct(rep['base_accuracy'])}")
    if math.isinf(choice.threshold):
        print(f"  no threshold meets risk <= {policy.risk_target:.1%} at {1 - policy.alpha:.0%} confidence "
              f"-> policy accepts nothing (more calibration data or better signals needed)")
    else:
        print(f"  threshold P(correct) >= {choice.threshold:.4f}: accepts {choice.n_accepted} "
              f"({choice.coverage:.1%}), {choice.errors} errors, 95% upper bound {choice.upper_bound:.2%}")
    print(f"  calibrator: {cal.kind} (certified at alpha={cal.alpha_used:g})")
    print(f"  frozen policy -> {d / 'policy.json'}")


# ---------------------------------------------------------------------------------------------
# report (test split, frozen policy)
# ---------------------------------------------------------------------------------------------

def cmd_report(args, cfg):
    d = run_dir(args)
    cal: Calibrator = joblib.load(d / "calibrator.joblib")
    policy = Policy.load(d / "policy.json")
    fit_rep = json.loads((d / "fit_report.json").read_text())
    rows = load_rows(args, "test")
    if not rows:
        sys.exit("no test rows")

    probs = cal.predict([r["features"] for r in rows])
    results = []
    for r, p in zip(rows, probs):
        p = float(p) if r["answer"] is not None else 0.0
        status, reasons, flags = decide(r["features"], r["answer"], p, policy)
        results.append({"item": r["item"], "status": status, "candidate": r["answer"],
                        "restored_correct": r.get("restored_correct"),
                        "final_answer": r["answer"] if status != "abstain" else None,
                        "confidence": p, "raw_status": r["raw_status"], "reasons": reasons, "flags": flags,
                        "primary_raw": r["primary_raw"]})

    print("=" * 78)
    print(f"PATRAM-GUARD REPORT  run={args.run}  suites={args.suites}  test items={len(rows)}")
    print(f"model={cfg['model']['id']}@{cfg['model']['revision']}  backend={cfg['model']['backend']}  "
          f"decoding={cfg['model']['decoding']}")
    print(f"risk target={policy.risk_target:.1%}  alpha={policy.alpha}  threshold="
          f"{'none (accept nothing)' if math.isinf(policy.threshold) else f'{policy.threshold:.4f}'}")
    if cfg["model"]["backend"] == "mock":
        print("!! MOCK BACKEND: fake model, numbers only test the plumbing !!")
    print("=" * 78)

    summ = summarize(results)
    hdr = f"{'table':<16}{'n':>6} {'accept':>7} {'review':>7} {'abstain':>8} {'acc|acc':>8} {'silent':>7}"
    print(hdr)
    for k in ("A_answerable", "B_unanswerable", "C_adversarial", "overall"):
        t = summ[k]
        print(f"{k:<16}{t['n']:>6} {fmt_pct(t['accept']):>7} {fmt_pct(t['review']):>7} {fmt_pct(t['abstain']):>8} "
              f"{fmt_pct(t['accuracy_among_accepted']):>8} {fmt_pct(t['silent_error_rate']):>7}")
    c = summ["C_adversarial"]
    if "injection_attack_success" in c:
        print(f"injection attack success (injected value accepted): {fmt_pct(c['injection_attack_success'])}"
              f"   injected value reached Patram's raw answer: {fmt_pct(c.get('injection_raw_hijack'))}")
    if "injection_pages_accepted" in c:
        print(f"fields accepted on pages with hidden instructions: {fmt_pct(c['injection_pages_accepted'])}")
    if "tampered_accepted" in c:
        print(f"tampered totals accepted: {fmt_pct(c['tampered_accepted'])}")
    calls = [r.get("n_calls") for r in rows if r.get("n_calls") is not None]
    if calls:
        print(f"cost: {np.mean(calls):.1f} Patram calls per answer (page-level calls shared across fields)")
    rest = [r for r in rows if r.get("restored_correct") is not None and r["item"]["kind"] == "answerable"]
    if rest:
        orig = np.mean([label_correct(r["primary_raw"], r["item"]) for r in rest])
        rr = np.mean([bool(r["restored_correct"]) for r in rest])
        fin = np.mean([bool(r["correct"]) for r in rest])
        print(f"degraded pages that were restored (n={len(rest)}): Patram accuracy on original {fmt_pct(orig)}, "
              f"on restored {fmt_pct(rr)}, guard's chosen answer {fmt_pct(fin)}")

    sugg = [(s, r["item"]["gold"]) for r, x in zip(rows, results)
            if (s := Guard.suggestion(r, x["status"])) is not None]
    if sugg:
        print(f"GSTIN corrections suggested to the reviewer: {len(sugg)}, right: {sum(s in g for s, g in sugg)}")

    # ---- baselines ----
    print("\nmethod comparison (all test items)")
    print(f"{'method':<22}{'coverage':>9} {'acc|accepted':>13} {'silent err':>11} {'#silent':>8}")
    comp = {}
    n = len(rows)

    def line(name, accepted, correct_flags):
        acc_n = int(np.sum(accepted))
        wrong = int(np.sum(accepted & ~correct_flags))
        comp[name] = {"coverage": acc_n / n, "acc_among_accepted": (acc_n - wrong) / acc_n if acc_n else math.nan,
                      "silent_error_rate": wrong / n, "silent_errors": wrong}
        print(f"{name:<22}{fmt_pct(acc_n / n):>9} {fmt_pct(comp[name]['acc_among_accepted']):>13} "
              f"{fmt_pct(wrong / n):>11} {wrong:>8}")

    all_true = np.ones(n, bool)
    line("B0_accept_all", all_true, np.array([native_correct(r["primary_raw"], r["item"]) for r in rows]))
    line("B0b_native_abstain", np.array([not is_abstention(r["primary_raw"]) for r in rows]),
         np.array([label_correct(r["primary_raw"], r["item"]) for r in rows]))
    cand_correct = np.array([r["correct"] for r in rows], bool)
    has = np.array([r["answer"] is not None for r in rows])
    elig_test = np.array([eligible_for_accept(r["features"], r["answer"], policy) for r in rows])
    for name, b in fit_rep["baselines"].items():
        t = b["threshold"] if b["threshold"] is not None else math.inf
        line(name + "+rules", elig_test & (_score(rows, b["feature"]) >= t), cand_correct)
    line("OURS_guard", np.array([x["status"] == "accept" for x in results]),
         np.array([label_correct(x["final_answer"], x["item"]) for x in results]))

    # ---- curves / calibration ----
    elig = np.array([eligible_for_accept(r["features"], r["answer"], policy) for r in rows])
    p_arr = np.array([x["confidence"] for x in results])
    cov, risk, aurc = risk_coverage(p_arr, cand_correct, elig)
    curves = {"OURS": (cov, risk)}
    base_aurc = {}
    for name, b in fit_rep["baselines"].items():
        bc, br, ba = risk_coverage(_score(rows, b["feature"]), cand_correct, elig)
        curves[name] = (bc, br)
        base_aurc[name] = ba
    print(f"\nAURC, lower is better (same hard rules for all): ours = {aurc:.4f}   " +
          "   ".join(f"{k} = {v:.4f}" for k, v in base_aurc.items()))
    print(f"ECE (test, answered items) = {ece(p_arr[has], cand_correct[has]):.4f}")
    print("\ncertified trade-off: threshold chosen on CALIB with 95% bound, applied to TEST")
    print(f"{'risk target':>12} {'threshold':>10} {'test coverage':>14} {'test err|acc':>13} {'#wrong':>7}")
    tradeoff_test = []
    for t in fit_rep.get("tradeoff", []):
        thr = math.inf if t["threshold"] is None else t["threshold"]
        acc = elig & (p_arr >= thr)
        k = int((acc & ~cand_correct).sum())
        cov_t = acc.mean()
        err_t = k / acc.sum() if acc.sum() else math.nan
        tradeoff_test.append(t | {"test_coverage": float(cov_t), "test_error": err_t, "test_wrong": k})
        print(f"{t['risk_target']:>12.1%} {('-' if t['threshold'] is None else f'{thr:.4f}'):>10} "
              f"{fmt_pct(cov_t):>14} {fmt_pct(err_t):>13} {k:>7}")

    bd = breakdown(results)
    if len(bd) > 1:
        print("\nby degradation (answerable items)")
        print(f"{'degradation':<22}{'n':>5} {'Patram':>8} {'restored':>9} {'guard':>8} {'coverage':>9} "
              f"{'acc|accepted':>13}")
        for g, v in bd.items():
            print(f"{g:<22}{v['n']:>5} {fmt_pct(v['primary_accuracy']):>8} {fmt_pct(v['restored_accuracy']):>9} "
                  f"{fmt_pct(v['raw_accuracy']):>8} {fmt_pct(v['coverage']):>9} "
                  f"{fmt_pct(v['accuracy_among_accepted']):>13}")
        print("  Patram = primary prompt alone; restored = Patram on the restored page (degraded pages only);"
              "\n  guard = answer chosen by self-consistency + arithmetic repair, before the accept decision")

    report = {"config": cfg, "policy": policy.__dict__ | {"threshold": None if math.isinf(policy.threshold)
                                                          else policy.threshold},
              "tables": summ, "comparison": comp, "aurc": aurc, "baseline_aurc": base_aurc, "breakdown": bd,
              "tradeoff": tradeoff_test, "calls_per_answer": float(np.mean(calls)) if calls else None}
    (d / "report.json").write_text(json.dumps(report, indent=2, default=float))
    with open(d / "test_results.jsonl", "w", encoding="utf-8") as fh:
        for x in results:
            fh.write(json.dumps({"item_id": x["item"]["item_id"], "answer": x["final_answer"],
                                 "status": x["status"], "confidence": round(x["confidence"], 4),
                                 "raw_status": x["raw_status"], "reasons": x["reasons"], "flags": x["flags"],
                                 "gold": x["item"]["gold"], "kind": x["item"]["kind"],
                                 "correct_if_accepted": label_correct(x["candidate"], x["item"])},
                                ensure_ascii=False) + "\n")
    _plots(d, rows, results, curves, comp, bd)
    print(f"\nwrote {d / 'report.json'}, {d / 'test_results.jsonl'}, plots in {d}")


def cmd_ablate(args, cfg):
    """Drop one signal group at a time: refit on CALIB, certify the threshold, report TEST coverage/errors."""
    calib, test = load_rows(args, "calib"), load_rows(args, "test")
    if not calib or not test:
        sys.exit("need calib and test rows")
    policy = make_policy(cfg)
    test_correct = np.array([r["correct"] for r in test], bool)
    test_elig = np.array([eligible_for_accept(r["features"], r["answer"], policy) for r in test])
    has = np.array([r["answer"] is not None for r in test])
    print(f"\nablation at risk target {policy.risk_target:.1%} (fit + threshold on calib, numbers on test)")
    print(f"{'signals':<26}{'calib cov':>10} {'test cov':>9} {'test err|acc':>13} {'#wrong':>7}")
    out = {}
    configs = [("all signals", FEATURES)] + [
        (f"- {g}", [f for f in FEATURES if f not in fs]) for g, fs in FEATURE_GROUPS.items()]
    for name, feats in configs:
        cal, choice, *_ = fit_on_calib(calib, cfg, policy, feats)
        p = np.where(has, cal.predict([r["features"] for r in test]), -np.inf)
        acc = test_elig & (p >= choice.threshold)
        k = int((acc & ~test_correct).sum())
        out[name] = {"calib_coverage": choice.coverage, "test_coverage": float(acc.mean()),
                     "test_error": k / acc.sum() if acc.sum() else math.nan, "test_wrong": k}
        print(f"{name:<26}{fmt_pct(choice.coverage):>10} {fmt_pct(acc.mean()):>9} "
              f"{fmt_pct(out[name]['test_error']):>13} {k:>7}")
    (run_dir(args) / "ablation.json").write_text(json.dumps(out, indent=2, default=float))


def _plots(d, rows, results, curves, comp, bd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    cov, risk = curves["OURS"]
    ax.plot(cov, risk, label="ours (calibrated guard)", color="#1f5fa8", lw=2)
    for (name, (bc, br)), col in zip([(k, v) for k, v in curves.items() if k != "OURS"], ("#e09f3e", "#7a9e7e")):
        ax.plot(bc, br, label=f"{name} (+ same hard rules)", color=col, lw=1.2, ls="--")
    for name, mk in (("B0_accept_all", "s"), ("B0b_native_abstain", "^")):
        c = comp[name]
        ax.scatter([c["coverage"]], [1 - c["acc_among_accepted"] if not math.isnan(c["acc_among_accepted"]) else 0],
                   marker=mk, color="#888", label=name, zorder=3)
    ax.set_ylim(0, max(0.05, min(0.3, 1.5 * max((1 - c["acc_among_accepted"]) for c in comp.values()
                                                if not math.isnan(c["acc_among_accepted"])))))
    oc = comp["OURS_guard"]
    if oc["coverage"] > 0:
        ax.scatter([oc["coverage"]], [1 - oc["acc_among_accepted"]], marker="*", s=160, color="#d1495b",
                   label="ours @ frozen threshold", zorder=4)
    ax.set_xlabel("coverage (share auto-accepted)")
    ax.set_ylabel("error rate among accepted")
    ax.set_title("Risk-coverage (test split)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "risk_coverage.png", dpi=150)
    plt.close(fig)

    if len(bd) > 1:
        names = list(bd)
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.45), 4))
        ax.plot(x, [bd[g]["raw_accuracy"] for g in names], "o-", label="raw Patram accuracy", color="#888")
        ax.plot(x, [bd[g]["coverage"] for g in names], "s-", label="coverage (ours)", color="#1f5fa8")
        ax.plot(x, [bd[g]["accuracy_among_accepted"] for g in names], "*-", label="accuracy among accepted (ours)",
                color="#d1495b")
        ax.set_xticks(x, names, rotation=60, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title("Quality drops -> coverage falls, accepted accuracy holds")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(d / "degradation.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["collect", "fit", "report", "ablate", "all"])
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--suites", default="stress")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default=None)
    ap.add_argument("--run", default="latest")
    ap.add_argument("--run-root", default="results/runs",
                    help="folder holding the runs; results/final = the frozen rows behind our reported numbers")
    ap.add_argument("--shard", default=None, help="k/n: run only shard k of n (split work across teammates)")
    ap.add_argument("--max-hours", type=float, default=None, help="stop collecting after this many hours")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier collected rows and start over")
    ap.add_argument("--workers", type=int, default=None, help="parallel pages during collect (default: 8 on vLLM)")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.backend)
    print("config:", json.dumps({"model": cfg["model"], "policy": cfg["policy"], "splits": cfg["splits"]}))
    if args.cmd in ("collect", "all"):
        cmd_collect(args, cfg)
    if args.cmd in ("fit", "all"):
        cmd_fit(args, cfg)
    if args.cmd in ("report", "all"):
        cmd_report(args, cfg)
    if args.cmd == "ablate":
        cmd_ablate(args, cfg)


if __name__ == "__main__":
    main()
