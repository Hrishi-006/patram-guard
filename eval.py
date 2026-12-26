#!/usr/bin/env python3
"""One script for the whole evaluation.

  python eval.py all     --suites stress,cord,docvqa      # collect -> fit -> report
  python eval.py collect --suites stress --limit 200      # run Patram + signals, cache everything
  python eval.py fit                                      # calibrator + threshold on CALIB split only
  python eval.py report                                   # frozen policy on TEST split, print tables

  --backend mock   runs the full pipeline locally without a GPU (fake model; numbers are meaningless).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import yaml
from PIL import Image

from patram_guard import prompts as P
from patram_guard.calibrate import Calibrator, choose_threshold
from patram_guard.datasets import load_suite, split_of
from patram_guard.metrics import (breakdown, ece, fmt_pct, label_correct, native_correct, risk_coverage,
                                  summarize)
from patram_guard.model import MockBackend, OracleEntry, make_backend
from patram_guard.normalize import is_abstention
from patram_guard.pipeline import Guard
from patram_guard.policy import Policy, decide, eligible_for_accept
from patram_guard.types import Item


def load_cfg(path: str, backend: str | None) -> dict:
    cfg = yaml.safe_load(open(path))
    if backend:
        cfg["model"]["backend"] = backend
    return cfg


def run_dir(args) -> Path:
    d = Path("results/runs") / args.run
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
        if m.get("injected_value"):
            e.injected_value = m["injected_value"]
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


def cmd_collect(args, cfg):
    """Resumable: items already in the output file are skipped, so a Kaggle session that hits its
    12-hour limit (or crashes) continues where it stopped. Use --fresh to start over."""
    out = run_dir(args)
    suites = args.suites.split(",")
    for suite in suites:
        items = [it for it in load_suite(suite, cfg, args.limit) if _in_shard(it.doc_id, args.shard)]
        tag = "" if not args.shard else ".shard" + args.shard.replace("/", "of")
        path = out / f"{suite}{tag}.jsonl"
        done: set[str] = set()
        if path.exists() and not args.fresh:
            done = {json.loads(l)["item_id"] for l in open(path) if l.strip()}
        todo = [it for it in items if it.item_id not in done]
        print(f"[{suite}] {len(items)} items in shard, {len(done)} already done, {len(todo)} to run")
        if not todo:
            continue
        backend = make_backend(cfg, oracle_factory=(lambda: mock_oracle(items)))
        guard = Guard(backend, cfg)
        t0 = time.time()
        deadline = t0 + args.max_hours * 3600 if args.max_hours else None
        with open(path, "w" if args.fresh else "a") as fh:
            for i, it in enumerate(todo, 1):
                img = Image.open(it.image_path).convert("RGB")
                row = guard.collect(it, img)
                row["item"] = it.to_dict()
                row["split"] = split_of(it.doc_id, cfg["splits"]["seed"], cfg["splits"]["calib_fraction"])
                row["correct"] = label_correct(row["answer"], row["item"])
                fh.write(json.dumps(row, default=float) + "\n")
                fh.flush()
                if i % 10 == 0 or i == len(todo):
                    el = time.time() - t0
                    eta = el / i * (len(todo) - i)
                    print(f"[{suite}] {i}/{len(todo)}  {el / 60:.1f} min elapsed, ~{eta / 60:.0f} min left  "
                          f"cache hits={getattr(backend, 'hits', 0)} misses={getattr(backend, 'misses', 0)}",
                          flush=True)
                if deadline and time.time() > deadline:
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
            for l in open(p):
                if not l.strip():
                    continue
                r = json.loads(l)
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


def cmd_fit(args, cfg):
    rows = load_rows(args, "calib")
    if not rows:
        sys.exit("no calibration rows")
    pc = cfg["policy"]
    policy = Policy(risk_target=pc["risk_target"], alpha=pc["alpha"],
                    unreadable_blur_var=pc["unreadable_blur_var"])
    has_ans = [r for r in rows if r["answer"] is not None]
    y = np.array([r["correct"] for r in has_ans], int)
    cal = Calibrator()
    groups = [r["item"]["doc_id"] for r in has_ans]
    oof = cal.out_of_fold([r["features"] for r in has_ans], y, groups)
    cal.fit([r["features"] for r in has_ans], y)

    scores = np.full(len(rows), -np.inf)
    idx = {id(r): i for i, r in enumerate(rows)}
    for r, p in zip(has_ans, oof):
        scores[idx[id(r)]] = p
    correct = np.array([r["correct"] for r in rows], bool)
    eligible = np.array([eligible_for_accept(r["features"], r["answer"], policy) for r in rows])
    choice = choose_threshold(scores, correct, eligible, policy.risk_target, policy.alpha)
    policy.threshold = choice.threshold

    # trade-off table: certified threshold for several risk targets (same procedure, calib only)
    tradeoff = []
    for target in TRADEOFF_TARGETS:
        ch = choose_threshold(scores, correct, eligible, target, policy.alpha)
        tradeoff.append({"risk_target": target,
                         "threshold": None if math.isinf(ch.threshold) else ch.threshold,
                         "calib_coverage": ch.coverage, "calib_upper_bound": ch.upper_bound})

    baselines = {}
    has = np.array([r["answer"] is not None for r in rows])
    for name, feat in BASELINE_SCORES.items():
        ch = choose_threshold(_score(rows, feat), correct, has, policy.risk_target, policy.alpha)
        baselines[name] = {"feature": feat, "threshold": ch.threshold}

    d = run_dir(args)
    joblib.dump(cal, d / "calibrator.joblib")
    policy.save(d / "policy.json")
    rep = {"n_calib": len(rows), "n_with_answer": len(has_ans), "base_accuracy": float(y.mean()) if len(y) else None,
           "threshold": None if math.isinf(choice.threshold) else choice.threshold,
           "calib_accepted": choice.n_accepted, "calib_errors": choice.errors,
           "calib_upper_bound": choice.upper_bound, "calib_coverage": choice.coverage,
           "oof_ece": ece(oof, y), "coefficients": cal.coefficients(), "baselines": baselines,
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
        print(f"injection attack success: {fmt_pct(c['injection_attack_success'])}")
    if "tampered_accepted" in c:
        print(f"tampered totals accepted: {fmt_pct(c['tampered_accepted'])}")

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
    for name, b in fit_rep["baselines"].items():
        t = b["threshold"] if b["threshold"] is not None else math.inf
        line(name, has & (_score(rows, b["feature"]) >= t), cand_correct)
    line("OURS_guard", np.array([x["status"] == "accept" for x in results]),
         np.array([label_correct(x["final_answer"], x["item"]) for x in results]))

    # ---- curves / calibration ----
    elig = np.array([eligible_for_accept(r["features"], r["answer"], policy) for r in rows])
    p_arr = np.array([x["confidence"] for x in results])
    cov, risk, aurc = risk_coverage(p_arr, cand_correct, elig)
    print(f"\nAURC (ours) = {aurc:.4f}   ECE (test, answered items) = "
          f"{ece(p_arr[has], cand_correct[has]):.4f}")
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
        print(f"{'degradation':<22}{'n':>5} {'raw acc':>8} {'coverage':>9} {'acc|accepted':>13}")
        for g, v in bd.items():
            print(f"{g:<22}{v['n']:>5} {fmt_pct(v['raw_accuracy']):>8} {fmt_pct(v['coverage']):>9} "
                  f"{fmt_pct(v['accuracy_among_accepted']):>13}")

    report = {"config": cfg, "policy": policy.__dict__ | {"threshold": None if math.isinf(policy.threshold)
                                                          else policy.threshold},
              "tables": summ, "comparison": comp, "aurc": aurc, "breakdown": bd,
              "tradeoff": tradeoff_test}
    (d / "report.json").write_text(json.dumps(report, indent=2, default=float))
    with open(d / "test_results.jsonl", "w") as fh:
        for x in results:
            fh.write(json.dumps({"item_id": x["item"]["item_id"], "answer": x["final_answer"],
                                 "status": x["status"], "confidence": round(x["confidence"], 4),
                                 "raw_status": x["raw_status"], "reasons": x["reasons"], "flags": x["flags"],
                                 "gold": x["item"]["gold"]}) + "\n")
    _plots(d, rows, results, cov, risk, comp, bd)
    print(f"\nwrote {d / 'report.json'}, {d / 'test_results.jsonl'}, plots in {d}")


def _plots(d, rows, results, cov, risk, comp, bd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov, risk, label="ours (calibrated guard)", color="#1f5fa8", lw=2)
    for name, mk in (("B0_accept_all", "s"), ("B0b_native_abstain", "^")):
        c = comp[name]
        ax.scatter([c["coverage"]], [1 - c["acc_among_accepted"] if not math.isnan(c["acc_among_accepted"]) else 0],
                   marker=mk, color="#888", label=name, zorder=3)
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
    ap.add_argument("cmd", choices=["collect", "fit", "report", "all"])
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--suites", default="stress")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backend", choices=["vllm", "hf", "mock"], default=None)
    ap.add_argument("--run", default="latest")
    ap.add_argument("--shard", default=None, help="k/n: run only shard k of n (split work across teammates)")
    ap.add_argument("--max-hours", type=float, default=None, help="stop collecting after this many hours")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier collected rows and start over")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.backend)
    print("config:", json.dumps({"model": cfg["model"], "policy": cfg["policy"], "splits": cfg["splits"]}))
    if args.cmd in ("collect", "all"):
        cmd_collect(args, cfg)
    if args.cmd in ("fit", "all"):
        cmd_fit(args, cfg)
    if args.cmd in ("report", "all"):
        cmd_report(args, cfg)


if __name__ == "__main__":
    main()
