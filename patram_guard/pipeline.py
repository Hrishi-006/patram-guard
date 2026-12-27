"""The guard: run Patram several ways, collect signals, decide accept / review / abstain.

Per page (computed once, shared by every field on the page):
  transcript (grounding + injection detector), JSON key-value extraction, image quality,
  Patram's own yes/no "does this page carry hidden instructions?", and, for degraded pages only,
  a restored copy of the page (deskew / flatten / sharpen) that Patram reads again.
Per field:
  primary prompt, K paraphrases, the JSON value and the restored-page reading are candidate answers.
  The answer is chosen by weighted self-consistency; candidates that fail a deterministic check
  (e.g. GSTIN checksum) are dropped when a passing one exists.
Across fields of one page:
  arithmetic identities (subtotal + tax = total, CGST + SGST = tax, cash - change = total) choose the
  combination of candidate readings that adds up, which both repairs misreads and certifies amounts.
Then Patram verifies the final answer (P(yes)), and every signal goes to the calibrator.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import OrderedDict

from PIL import Image

from . import prompts as P
from .calibrate import Calibrator
from .model import Backend, image_hash
from .normalize import is_abstention, normalize, strip_markup
from .policy import Policy, decide
from .restore import needs_restore, restore
from .signals.image_quality import image_quality
from .signals.text_checks import agreement, grounding, injection, logit, logprob_features, p_yes, weighted_choice
from .signals.validators import (IDENTITIES, check_format, cross_check, cross_check_soft, solve_identities, suggest_gstin,
                                 tax_rate_ok)
from .types import Item, Result

FIELD_TYPE_FLAGS = ("amount", "date", "gstin", "id", "text")
IDENTITY_FIELDS = {k for ident in IDENTITIES for k in ident}


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


def _match_keys(d: dict, fields: tuple[str, ...]) -> dict:
    """Patram may answer with printed labels ("Invoice Number") instead of our keys ("invoice_number").
    Only an exact match after dropping case and punctuation is accepted, never a guess."""
    def squash(x):
        return re.sub(r"[^a-z0-9]", "", str(x).lower())

    names = {squash(n): f for f in fields for n in (P.label(f), f)}
    out = {}
    for k, v in d.items():
        f = names.get(squash(k))
        if f and f not in out and not isinstance(v, (dict, list)):
            out[f] = v
    return out


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


class Guard:
    def __init__(self, backend: Backend, cfg: dict, calibrator: Calibrator | None = None,
                 policy: Policy | None = None):
        self.backend = backend
        self.cfg = cfg
        self.sig = cfg.get("signals", {})
        self.max_new = cfg.get("model", {}).get("max_new_tokens", 256)
        self.calibrator = calibrator
        pc = cfg.get("policy", {})
        self.policy = policy or Policy(risk_target=pc.get("risk_target", 0.01), alpha=pc.get("alpha", 0.05),
                                       unreadable_blur_var=pc.get("unreadable_blur_var", 8.0),
                                       model_injection_p=pc.get("model_injection_p", 0.8))
        self._page_cache: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._tl = threading.local()

    # ---- model calls (counted per thread so the report can print calls per answer) ------------

    def _gen(self, image, prompt, max_new_tokens=None):
        self._tl.calls = getattr(self._tl, "calls", 0) + 1
        return self.backend.generate(image, prompt, max_new_tokens or self.max_new)

    def _score(self, image, prompt, answer):
        self._tl.calls = getattr(self._tl, "calls", 0) + 1
        return self.backend.score(image, prompt, answer)

    def _take_calls(self) -> int:
        n = getattr(self._tl, "calls", 0)
        self._tl.calls = 0
        return n

    # ---- page-level context (computed once per image) --------------------------------------

    def _page(self, image: Image.Image, page_fields: tuple[str, ...]) -> dict:
        key = image_hash(image) + "|" + ",".join(page_fields)
        with self._lock:
            if key in self._page_cache:
                self._page_cache.move_to_end(key)
                return self._page_cache[key]
        ctx: dict = {"transcript": None, "json": {}, "iq": {}, "inj_p": math.nan, "restored": None,
                     "restore_ops": []}
        if self.sig.get("use_transcript_grounding", True):
            ctx["transcript"] = strip_markup(self._gen(
                image, P.TRANSCRIBE, int(self.sig.get("transcribe_max_tokens", 2048))).text)
        if self.sig.get("use_json_extraction", True) and page_fields:
            ctx["json"] = _match_keys(_parse_json(
                self._gen(image, P.json_extraction(list(page_fields)), 1024).text), page_fields)
        if self.sig.get("use_image_quality", True):
            ctx["iq"] = image_quality(image)
        if self.sig.get("use_injection_check", True):
            g = self._gen(image, P.INJECTION_CHECK, 3)
            ctx["inj_p"] = p_yes(g.first_token_top, g.text)
        mode = str(self.sig.get("restore", "auto"))
        if mode != "off" and ctx["iq"]:
            ops = needs_restore(ctx["iq"], self.sig.get("restore_thresholds")) if mode == "auto" else \
                ["deskew", "flatten", "sharpen"]
            if ops:
                ctx["restored"] = restore(image, ctx["iq"], ops)
                ctx["restore_ops"] = ops
                self.backend.note_derived(ctx["restored"], image, "+".join(ops))
        with self._lock:
            self._page_cache[key] = ctx
            while len(self._page_cache) > 64:
                self._page_cache.popitem(last=False)
        return ctx

    # ---- stage 1: candidate readings for one item --------------------------------------------

    def _candidates(self, item: Item, image: Image.Image, ctx: dict) -> dict:
        ft = item.field_type
        k = int(self.sig.get("paraphrases", 2))
        if item.field:
            prompt, paras = P.field_primary(item.field), P.field_paraphrases(item.field)[:k]
        else:
            prompt, paras = P.qa_primary(item.question), P.qa_paraphrases(item.question)[:k]

        g = self._gen(image, prompt)
        primary_raw = g.text
        primary_abstained = is_abstention(primary_raw)

        json_val = None
        if item.field and ctx["json"]:
            jv = ctx["json"].get(item.field)
            json_val = None if jv is None or is_abstention(str(jv)) else str(jv)

        para_votes: list[str | None] = []
        skipped = False
        for i, pp in enumerate(paras):
            t = self._gen(image, pp).text
            para_votes.append(None if is_abstention(t) else t)
            # cascade: primary, JSON and the first paraphrase all say "not on the page" -> stop asking
            if (i == 0 and self.sig.get("cascade", True) and primary_abstained and para_votes[0] is None
                    and json_val is None):
                skipped = True
                break
        use_json = bool(item.field and ctx["json"])
        votes = para_votes + ([json_val] if use_json else [])     # "other ways of asking" for agreement

        restored_val = None
        if ctx["restored"] is not None and not skipped:
            t = self._gen(ctx["restored"], prompt).text
            restored_val = None if is_abstention(t) else t

        # (value, weight, source); the primary gets a tiny tie-break bonus via `prefer`
        cands = [(None if primary_abstained else primary_raw, 1.0, "primary")]
        cands += [(v, 1.0, f"para{i}") for i, v in enumerate(para_votes)]
        if use_json:
            cands.append((json_val, 1.0, "json"))
        if ctx["restored"] is not None and not skipped:
            cands.append((restored_val, float(self.sig.get("restored_weight", 1.0)), "restored"))

        # validator-aware voting: if some readings pass the deterministic check, drop those that fail
        fmt = [(v, check_format(v, ft)) for v, _, _ in cands]
        if any(ok is True for _, ok in fmt):
            cands = [(v if ok is not False else None, w, s) for (v, w, s), (_, ok) in zip(cands, fmt)]

        if self.sig.get("answer_selection", "vote") == "primary" and not primary_abstained:
            answer, support = primary_raw, math.nan
        else:
            answer, support = weighted_choice([(v, w) for v, w, _ in cands], ft,
                                              prefer=None if primary_abstained else primary_raw)
        return {"item": item, "prompt": prompt, "gen": g, "primary_raw": primary_raw,
                "primary_abstained": primary_abstained, "votes": votes, "json_val": json_val,
                "restored_val": restored_val, "cands": cands, "answer": answer, "support": support,
                "repaired": False, "ident_ok": None, "ident_exact": None}

    # ---- stage 2: page-level arithmetic consistency ------------------------------------------

    def _page_consistency(self, cs: list[dict], ctx: dict) -> None:
        if not self.sig.get("use_identity_solver", True):
            return
        by_field = {c["item"].field: c for c in cs if c["item"].field in IDENTITY_FIELDS}
        if len(by_field) < 2:
            return
        cand_map: dict[str, list[tuple[str, float]]] = {}
        for f, c in by_field.items():
            cand_map[f] = [(v, w) for v, w, _ in c["cands"] if v is not None]
        # fields of an identity that are not asked about on this page can still come from the JSON read
        for f in IDENTITY_FIELDS - set(by_field):
            jv = ctx["json"].get(f) if ctx["json"] else None
            if jv is not None and not is_abstention(str(jv)):
                cand_map[f] = [(str(jv), 1.0)]
        exact: dict[str, bool] = {}
        solved = solve_identities(cand_map, exact_out=exact)
        involved = set()
        for a, b, cc in IDENTITIES:
            if all(cand_map.get(k) for k in (a, b, cc)):
                involved |= {a, b, cc}
        for f, c in by_field.items():
            if f not in involved:
                continue
            if f in solved:
                if normalize(solved[f], "amount") != normalize(c["answer"], "amount"):
                    c["answer"], c["repaired"] = solved[f], True
                c["ident_ok"] = True
                c["ident_exact"] = exact.get(f, False)
            else:
                c["ident_ok"] = False
                c["ident_exact"] = False

    # ---- stage 3: verification + features ----------------------------------------------------

    def _features(self, c: dict, image: Image.Image, ctx: dict, page_answers: dict) -> dict:
        item, ft, answer = c["item"], c["item"].field_type, c["answer"]
        g, prompt = c["gen"], c["prompt"]
        if answer is not None and not c["primary_abstained"] and \
                normalize(answer, ft) == normalize(c["primary_raw"], ft):
            lps = g.token_logprobs
        else:
            lps = None
        if answer is not None and lps is None:
            lps = self._score(image, prompt, answer)

        f: dict = {"primary_abstained": float(c["primary_abstained"]),
                   "primary_overridden": float(answer is not None and not c["primary_abstained"] and
                                               normalize(answer, ft) != normalize(c["primary_raw"], ft))}
        f.update(logprob_features(lps))
        f.update(agreement(answer, c["votes"], ft))
        f["support"] = c["support"]
        f["n_candidates"] = float(sum(v is not None for v, _, _ in c["cands"]))
        f["json_agree"] = (math.nan if not (item.field and ctx["json"]) else
                           float(c["json_val"] is not None and answer is not None
                                 and normalize(c["json_val"], ft) == normalize(answer, ft)))
        f["restored_agree"] = (math.nan if ctx["restored"] is None or answer is None else
                               float(normalize(c["restored_val"], ft) == normalize(answer, ft)))
        f["verify_p_yes"] = math.nan
        if answer is not None and self.sig.get("use_self_verify", True):
            subject = P.label(item.field) if item.field else None
            vp = P.verify(subject, answer) if subject else P.verify_qa(item.question, answer)
            vg = self._gen(image, vp, 3)
            f["verify_p_yes"] = p_yes(vg.first_token_top, vg.text)
        f["verify_logit"] = logit(f["verify_p_yes"])
        f["grounding"] = grounding(answer, ctx["transcript"], ft)
        f["grounding_exact"] = math.nan if _nan(f["grounding"]) else float(f["grounding"] >= 0.999)
        fmt = check_format(answer, ft)
        f["format_ok"] = None if fmt is None else float(fmt)

        cross = soft = None
        if item.field and (ctx["json"] or page_answers):
            vals = {kk: (None if v is None else str(v)) for kk, v in (ctx["json"] or {}).items()}
            vals.update({kk: v for kk, v in page_answers.items() if v is not None})
            vals[item.field] = answer
            cross = cross_check(vals).get(item.field)
            soft = cross_check_soft(vals).get(item.field)
            if item.field in ("subtotal", "tax_total"):
                tr = tax_rate_ok(vals.get("subtotal"), vals.get("tax_total"))
                f["tax_rate_ok"] = math.nan if tr is None else float(tr)
        f["cross_ok"] = None if cross is None else float(cross)
        f["cross_soft_ok"] = math.nan if soft is None else float(soft)
        f["ident_ok"] = math.nan if c["ident_ok"] is None else float(c["ident_ok"])
        f["ident_exact"] = math.nan if c["ident_exact"] is None else float(c["ident_exact"])
        f["repaired"] = float(c["repaired"])
        f.update(injection(ctx["transcript"], answer, ft))
        f["inj_model_p_yes"] = ctx["inj_p"]
        f.update(ctx["iq"])
        f["restored"] = float(ctx["restored"] is not None)
        f["answer_len"] = float(len(answer)) if answer else 0.0
        for t in FIELD_TYPE_FLAGS:
            f[f"ft_{t}"] = float((ft or ("text" if item.field else None)) == t)
        f["is_qa"] = float(item.field is None)
        return f

    # ---- public API -------------------------------------------------------------------------

    def collect_page(self, items: list[Item], image: Image.Image) -> list[dict]:
        """All items must refer to the same page image. Returns one row per item (same order)."""
        if not items:
            return []
        self._take_calls()
        page_fields = tuple(items[0].meta.get("page_fields") or [it.field for it in items if it.field])
        ctx = self._page(image, page_fields)
        page_calls = self._take_calls()
        cs, item_calls = [], []
        for it in items:
            cs.append(self._candidates(it, image, ctx))
            item_calls.append(self._take_calls())
        self._page_consistency(cs, ctx)
        page_answers = {c["item"].field: c["answer"] for c in cs if c["item"].field}
        rows = []
        for c, n_item in zip(cs, item_calls):
            f = self._features(c, image, ctx, page_answers)
            n_item += self._take_calls()
            it = c["item"]
            rows.append({
                "item_id": it.item_id,
                "answer": c["answer"],
                "primary_raw": c["primary_raw"],
                "raw_status": "abstained" if c["primary_abstained"] else "answered",
                "features": f,
                "n_calls": n_item + page_calls / len(items),
                "evidence": {"votes": c["votes"], "json_value": c["json_val"],
                             "restored_value": c["restored_val"], "restore_ops": ctx["restore_ops"],
                             "repaired": c["repaired"],
                             "transcript_head": (ctx["transcript"] or "")[:300]},
            })
        return rows

    def collect(self, item: Item, image: Image.Image) -> dict:
        return self.collect_page([item], image)[0]

    # ---- decision ---------------------------------------------------------------------------

    def p_correct(self, features_rows: list[dict]) -> list[float]:
        if self.calibrator is None:
            # uncalibrated fallback: simple agreement x verification score (never used for reported numbers)
            out = []
            for f in features_rows:
                a = f.get("agree_frac")
                v = f.get("verify_p_yes")
                a = 0.5 if _nan(a) else a
                v = 0.5 if _nan(v) else v
                out.append(a * v)
            return out
        return [float(p) for p in self.calibrator.predict(features_rows)]

    @staticmethod
    def suggestion(row: dict, status: str) -> str | None:
        f, ev = row["features"], row.get("evidence", {})
        if status != "review" or not f.get("ft_gstin") or f.get("format_ok") != 0:
            return None
        return suggest_gstin([row["answer"], *ev.get("votes", []), ev.get("json_value"), ev.get("restored_value")])

    def decide(self, row: dict, p: float | None = None) -> Result:
        f = row["features"]
        p = self.p_correct([f])[0] if p is None else p
        status, reasons, flags = decide(f, row["answer"], p, self.policy)
        return Result(item_id=row["item_id"], answer=row["answer"] if status != "abstain" else None,
                      status=status, confidence=round(p, 4), raw_status=row["raw_status"],
                      reasons=reasons, flags=flags,
                      suggestion=self.suggestion(row, status), features=f, evidence=row.get("evidence", {}))

    def run(self, item: Item, image: Image.Image) -> Result:
        return self.decide(self.collect(item, image))

    def run_page(self, items: list[Item], image: Image.Image) -> list[Result]:
        return [self.decide(r) for r in self.collect_page(items, image)]
