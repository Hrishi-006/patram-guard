"""The guard: run Patram several ways, collect signals, decide accept / review / abstain."""

from __future__ import annotations

import json
import math
import re

from PIL import Image

from . import prompts as P
from .calibrate import Calibrator
from .model import Backend, image_hash
from .normalize import is_abstention, normalize
from .policy import Policy, decide
from .signals.image_quality import image_quality
from .signals.text_checks import agreement, grounding, injection, logprob_features, majority, p_yes
from .signals.validators import check_format, cross_check
from .types import Item, Result


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


class Guard:
    def __init__(self, backend: Backend, cfg: dict, calibrator: Calibrator | None = None,
                 policy: Policy | None = None):
        self.backend = backend
        self.cfg = cfg
        self.sig = cfg.get("signals", {})
        self.max_new = cfg.get("model", {}).get("max_new_tokens", 256)
        self.calibrator = calibrator
        self.policy = policy or Policy(risk_target=cfg.get("policy", {}).get("risk_target", 0.01),
                                       alpha=cfg.get("policy", {}).get("alpha", 0.05),
                                       unreadable_blur_var=cfg.get("policy", {}).get("unreadable_blur_var", 15.0))
        self._page_cache: dict[str, dict] = {}

    # ---- page-level context (computed once per image) --------------------------------------

    def _page(self, image: Image.Image, page_fields: tuple[str, ...]) -> dict:
        key = image_hash(image) + "|" + ",".join(page_fields)
        if key in self._page_cache:
            return self._page_cache[key]
        ctx: dict = {"transcript": None, "json": {}, "iq": {}}
        if self.sig.get("use_transcript_grounding", True):
            ctx["transcript"] = self.backend.generate(
                image, P.TRANSCRIBE, max_new_tokens=int(self.sig.get("transcribe_max_tokens", 2048))).text
        if self.sig.get("use_json_extraction", True) and page_fields:
            ctx["json"] = _parse_json(self.backend.generate(image, P.json_extraction(list(page_fields)),
                                                            max_new_tokens=1024).text)
        if self.sig.get("use_image_quality", True):
            ctx["iq"] = image_quality(image)
        if len(self._page_cache) > 256:
            self._page_cache.clear()
        self._page_cache[key] = ctx
        return ctx

    # ---- signal collection ------------------------------------------------------------------

    def collect(self, item: Item, image: Image.Image) -> dict:
        ft = item.field_type
        page_fields = tuple(item.meta.get("page_fields", [item.field] if item.field else []))
        ctx = self._page(image, page_fields)
        k = int(self.sig.get("paraphrases", 2))

        if item.field:
            prompt = P.field_primary(item.field)
            paras = P.field_paraphrases(item.field)[:k]
            subject = P.label(item.field)
        else:
            prompt = P.qa_primary(item.question)
            paras = P.qa_paraphrases(item.question)[:k]
            subject = None

        g = self.backend.generate(image, prompt, self.max_new)
        primary_raw = g.text
        primary_abstained = is_abstention(primary_raw)

        votes: list[str | None] = []
        for pp in paras:
            t = self.backend.generate(image, pp, self.max_new).text
            votes.append(None if is_abstention(t) else t)
        json_val = None
        if item.field and ctx["json"]:
            jv = ctx["json"].get(item.field)
            json_val = None if jv is None or is_abstention(str(jv)) else str(jv)
            votes.append(json_val)

        if not primary_abstained:
            answer = primary_raw
            lps = g.token_logprobs
        else:
            answer, _ = majority(votes, ft)
            lps = None
        if answer is not None and lps is None:
            lps = self.backend.score(image, prompt, answer)

        f: dict = {"primary_abstained": float(primary_abstained)}
        f.update(logprob_features(lps))
        f.update(agreement(answer, votes, ft))
        f["json_agree"] = (math.nan if not (item.field and ctx["json"]) else
                           float(json_val is not None and answer is not None
                                 and normalize(json_val, ft) == normalize(answer, ft)))
        f["verify_p_yes"] = math.nan
        if answer is not None and self.sig.get("use_self_verify", True):
            vp = P.verify(subject, answer) if subject else P.verify_qa(item.question, answer)
            vg = self.backend.generate(image, vp, max_new_tokens=3)
            f["verify_p_yes"] = p_yes(vg.first_token_top, vg.text)
        f["grounding"] = grounding(answer, ctx["transcript"], ft)
        fmt = check_format(answer, ft)
        f["format_ok"] = None if fmt is None else float(fmt)
        cross = None
        if item.field and ctx["json"]:
            vals = {kk: (None if v is None else str(v)) for kk, v in ctx["json"].items()}
            vals[item.field] = answer
            cross = cross_check(vals).get(item.field)
        f["cross_ok"] = None if cross is None else float(cross)
        f.update(injection(ctx["transcript"], answer, ft))
        f.update(ctx["iq"])
        f["answer_len"] = float(len(answer)) if answer else 0.0

        return {
            "item_id": item.item_id,
            "answer": answer,
            "primary_raw": primary_raw,
            "raw_status": "abstained" if primary_abstained else "answered",
            "features": f,
            "evidence": {"votes": votes, "json_value": json_val,
                         "transcript_head": (ctx["transcript"] or "")[:300]},
        }

    # ---- decision ---------------------------------------------------------------------------

    def p_correct(self, features_rows: list[dict]) -> list[float]:
        if self.calibrator is None:
            # uncalibrated fallback: simple agreement x verification score (never used for reported numbers)
            out = []
            for f in features_rows:
                a = f.get("agree_frac")
                v = f.get("verify_p_yes")
                a = 0.5 if a is None or (isinstance(a, float) and math.isnan(a)) else a
                v = 0.5 if v is None or (isinstance(v, float) and math.isnan(v)) else v
                out.append(a * v)
            return out
        return [float(p) for p in self.calibrator.predict(features_rows)]

    def decide(self, row: dict, p: float | None = None) -> Result:
        f = row["features"]
        p = self.p_correct([f])[0] if p is None else p
        status, reasons, flags = decide(f, row["answer"], p, self.policy)
        return Result(item_id=row["item_id"], answer=row["answer"] if status != "abstain" else None,
                      status=status, confidence=round(p, 4), raw_status=row["raw_status"],
                      reasons=reasons, flags=flags, features=f, evidence=row.get("evidence", {}))

    def run(self, item: Item, image: Image.Image) -> Result:
        return self.decide(self.collect(item, image))
