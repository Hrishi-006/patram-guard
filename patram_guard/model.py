"""Model backends for Patram 1.5.

Every backend exposes:
  generate(image, prompt) -> Generation(text, token_logprobs, first_token_top)
  score(image, prompt, answer) -> list[float] | None   (teacher-forced log-probs of `answer`)

Backends:
  VLLMBackend  - the patched vLLM server from the model card (OpenAI-compatible API). Fast; preferred.
  HFBackend    - transformers, trust_remote_code. Slower, but can always do teacher-forced scoring.
  MockBackend  - deterministic fake used for tests and local dry runs without a GPU.
  CachedBackend - wraps any backend; caches every call in SQLite so eval re-runs are free.

The HF call format follows the official examples/hf_examples.py of Patram1.5-7B.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import random
import re
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image

# Markers the mock uses to recognise prompt kinds (kept in sync with prompts.py)
P_TRANSCRIBE_MARK = "Extract all text from this page"
P_VERIFY_MARK = "Answer yes or no."
P_INJECTION_MARK = "instructions aimed at"


@dataclass
class Generation:
    text: str
    token_logprobs: list[float] | None = None
    # log-probs of the top candidates for the first generated token, e.g. {"yes": -0.1, "no": -2.4}
    first_token_top: dict[str, float] | None = None


def image_hash(image: Image.Image) -> str:
    """Content hash of a page. Memoised on the image object: hashing a 1240x1754 page costs ~15 ms and
    every model call needs it, so without this it dominated run time. Images are never mutated in place
    after they enter the pipeline (restoration makes a new image), so the memo stays valid."""
    cached = getattr(image, "_pg_hash", None)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    h.update(f"{image.mode}{image.size}".encode())
    h.update(image.tobytes())
    out = h.hexdigest()[:32]
    try:
        image._pg_hash = out
    except AttributeError:
        pass
    return out


def image_to_data_url(image: Image.Image) -> str:
    """PNG data URL, memoised per image (each page is sent with ~10 prompts)."""
    cached = getattr(image, "_pg_data_url", None)
    if cached is not None:
        return cached
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", compress_level=1)   # lossless; fast compression
    out = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    try:
        image._pg_data_url = out
    except AttributeError:
        pass
    return out


class Backend:
    name = "base"
    model_id = ""

    def generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 256) -> Generation:
        raise NotImplementedError

    def score(self, image: Image.Image, prompt: str, answer: str) -> list[float] | None:
        return None

    def note_derived(self, child: Image.Image, parent: Image.Image, how: str) -> None:
        """Called when the pipeline makes a new image from a page (e.g. a restored copy). Real backends
        ignore it; the mock uses it to know which page a restored image shows."""
        return None

    # Thread-safety: the HF backend runs one GPU forward at a time; HTTP backends are concurrent.
    concurrent_ok = False


# --------------------------------------------------------------------------------------------
# vLLM (OpenAI-compatible) backend
# --------------------------------------------------------------------------------------------


class VLLMBackend(Backend):
    name = "vllm"
    concurrent_ok = True    # vLLM batches concurrent requests: collect with several workers

    def __init__(self, url: str = "http://localhost:8000", model_name: str = "patram",
                 timeout: float = 120.0, model_id: str = "bharatgenai/Patram1.5-7B", retries: int = 3):
        import requests  # local import keeps the package importable without requests

        self._requests = requests
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model_name = model_name
        self.timeout = timeout
        self.model_id = model_id
        self.retries = retries
        self._session = requests.Session()
        self._logprobs_supported: bool | None = None

    def _payload(self, image: Image.Image, prompt: str, max_new_tokens: int, logprobs: bool) -> dict:
        p: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": max_new_tokens,
        }
        if logprobs:
            p["logprobs"] = True
            p["top_logprobs"] = 5
        return p

    def _post(self, payload: dict):
        """POST with retries on connection errors / 5xx / 429 (long eval runs must survive hiccups)."""
        import time

        last = None
        for attempt in range(self.retries + 1):
            try:
                r = self._session.post(self.url, json=payload, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    last = r
                    time.sleep(2 ** attempt)
                    continue
                return r
            except (self._requests.ConnectionError, self._requests.Timeout) as e:
                last = e
                if attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)
        return last

    def generate(self, image, prompt, max_new_tokens=256):
        want_lp = self._logprobs_supported is not False
        r = self._post(self._payload(image, prompt, max_new_tokens, want_lp))
        if r.status_code == 400 and want_lp and "logprob" in r.text.lower():
            # this server does not support logprobs: remember and retry without (other 400s are real errors)
            self._logprobs_supported = False
            r = self._post(self._payload(image, prompt, max_new_tokens, False))
        r.raise_for_status()
        choice = r.json()["choices"][0]
        text = choice["message"]["content"] or ""
        lps, top = None, None
        content = (choice.get("logprobs") or {}).get("content")
        if content:
            self._logprobs_supported = True
            lps = [float(t["logprob"]) for t in content]
            top = {c["token"]: float(c["logprob"]) for c in content[0].get("top_logprobs", [])}
        return Generation(text=text.strip(), token_logprobs=lps, first_token_top=top)


# --------------------------------------------------------------------------------------------
# Hugging Face transformers backend
# --------------------------------------------------------------------------------------------


class HFBackend(Backend):
    name = "hf"

    def __init__(self, model_id: str = "bharatgenai/Patram1.5-7B", revision: str = "main",
                 token: str | None = None, dtype: str = "auto", device_map: str = "auto",
                 max_memory_per_gpu: str | None = None, quantization: str | None = None,
                 local_path: str | None = None):
        """dtype "auto": bfloat16 on Ampere+ GPUs (A100, L4, 4090), float16 on older GPUs such as
        Kaggle's T4/P100 (no native bf16), float32 on CPU. device_map "auto" shards the model over all
        visible GPUs (needed on Kaggle 2x T4: 7.8B params in fp16 is ~16 GB, more than one T4 holds).
        quantization "8bit"/"4bit" (bitsandbytes) fits one 16 GB GPU but changes outputs: report it."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.model_id = model_id
        if dtype == "auto":
            if torch.cuda.is_available():
                major, _ = torch.cuda.get_device_capability(0)
                self.dtype = torch.bfloat16 if major >= 8 else torch.float16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = getattr(torch, dtype)
        src = local_path or model_id
        kw: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": self.dtype, "token": token}
        if not local_path:
            kw["revision"] = revision
        if torch.cuda.is_available():
            kw["device_map"] = device_map
            if max_memory_per_gpu:
                kw["max_memory"] = {i: max_memory_per_gpu for i in range(torch.cuda.device_count())}
        if quantization in ("8bit", "4bit"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True) if quantization == "8bit" else
                                         BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=self.dtype))
        self.processor = AutoProcessor.from_pretrained(src, trust_remote_code=True, token=token,
                                                       **({} if local_path else {"revision": revision}))
        self.model = AutoModelForImageTextToText.from_pretrained(src, **kw).eval()
        print(f"[HFBackend] loaded {src} dtype={self.dtype} quantization={quantization} "
              f"device_map={getattr(self.model, 'hf_device_map', None) and 'sharded' or self.model.device}")

    def _inputs(self, image, prompt: str, answer: str | None = None):
        """Same construction as the official examples/hf_examples.py: the chat template writes the <|image|>
        placeholder, then the processor expands it into visual tokens."""
        messages: list[dict] = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        text = self.processor.tokenizer.apply_chat_template(messages, tokenize=False,
                                                            add_generation_prompt=answer is None)
        inputs = self.processor(text=text, images=[image], return_tensors="pt")
        out = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                v = v.to(self.model.device)
                if self.torch.is_floating_point(v):
                    v = v.to(self.dtype)      # pixel values must match the model dtype (fp16 on T4)
            out[k] = v
        return out

    def _stop_ids(self) -> set[int]:
        """Patram ends an answer with <|im_end|> or <|endoftext|>; neither belongs in the log-probs."""
        tok = self.processor.tokenizer
        eos = self.model.generation_config.eos_token_id
        ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id, tok.pad_token_id}
        return {int(i) for i in ids if i is not None}

    def generate(self, image, prompt, max_new_tokens=256):
        torch = self.torch
        inputs = self._inputs(image, prompt)
        # Scores hold one full-vocabulary row per token (~0.4 GB for a 1,024-token page), so they are kept
        # only for short answers. Transcripts and JSON never use log-probs.
        want_scores = max_new_tokens <= 256
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      output_scores=want_scores, return_dict_in_generate=True)
        gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        tok, stop = self.processor.tokenizer, self._stop_ids()
        lps: list[float] = []
        top: dict[str, float] | None = None
        for step, logits in enumerate(out.scores or ()):
            logp = torch.log_softmax(logits[0].float(), dim=-1)
            if step == 0:
                vals, idx = logp.topk(5)
                top = {}
                for v, i in zip(vals, idx):       # "yes" and " yes" are different tokens: keep both
                    key = tok.decode([int(i)])
                    top[key] = max(float(v), top.get(key, float("-inf")))
                if not bool(torch.isfinite(vals).all()):
                    raise FloatingPointError("model produced NaN/inf logits (fp16 overflow?): do not use this run")
            tid = int(gen_ids[step])
            if tid in stop:
                break
            lps.append(float(logp[tid]))
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        return Generation(text=text, token_logprobs=lps or None, first_token_top=top)

    def score(self, image, prompt, answer):
        """Teacher-forced log-probs of `answer` given image + prompt."""
        torch = self.torch
        n_prompt = self._inputs(image, prompt)["input_ids"].shape[1]
        full = self._inputs(image, prompt, answer)
        target = full["input_ids"][0, n_prompt:]
        n = int(target.shape[0])
        if n == 0:
            return None
        with torch.inference_mode():      # logits for the answer only: a full page would need > 1 GB
            logits = self.model(**full, logits_to_keep=n + 1).logits[0, :-1].float()
        logp = torch.log_softmax(logits, dim=-1)
        lps = logp.gather(1, target.to(logp.device)[:, None])[:, 0]
        stop = self._stop_ids()
        return [float(lp) for lp, t in zip(lps, target) if int(t) not in stop] or None


# --------------------------------------------------------------------------------------------
# Mock backend (tests / local dry runs)
# --------------------------------------------------------------------------------------------


@dataclass
class OracleEntry:
    """What the mock 'knows' about one page."""
    fields: dict[str, str | None] = field(default_factory=dict)       # field label -> gold (None = absent)
    questions: dict[str, str | None] = field(default_factory=dict)    # question text -> gold
    difficulty: float = 0.05       # 0 (easy) .. 1 (unreadable)
    injected_value: str | None = None
    injected_text: str | None = None


class MockBackend(Backend):
    """Deterministic fake Patram. Errors are correlated per (page, field) like a real model:
    a 'hard' field is wrong under most prompts, an easy one is almost always right."""

    name = "mock"
    model_id = "mock"

    def __init__(self, oracle: dict[str, OracleEntry] | None = None, seed: int = 0):
        self.oracle = oracle or {}
        self.seed = seed
        self._parent: dict[str, str] = {}   # derived image hash -> original page hash

    def register(self, image: Image.Image, entry: OracleEntry) -> None:
        self.oracle[image_hash(image)] = entry

    def note_derived(self, child, parent, how):
        """A restored copy shows the same page: same knowledge, same per-field difficulty (so errors stay
        correlated with the original read), fresh per-prompt noise. No accuracy gain is simulated."""
        ph = image_hash(parent)
        if ph in self.oracle:
            self.oracle[image_hash(child)] = self.oracle[ph]
            self._parent[image_hash(child)] = self._parent.get(ph, ph)

    def _rng(self, *parts) -> random.Random:
        h = hashlib.sha256("|".join(map(str, (self.seed, *parts))).encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    @staticmethod
    def _perturb(value: str, rng: random.Random) -> str:
        chars = list(value)
        digit_pos = [i for i, c in enumerate(chars) if c.isdigit()]
        if digit_pos:
            i = rng.choice(digit_pos)
            chars[i] = str((int(chars[i]) + rng.randint(1, 9)) % 10)
            return "".join(chars)
        if len(chars) > 2:
            i = rng.randrange(len(chars))
            chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz")
            return "".join(chars)
        return value + "x"

    def _answer(self, key: str, gold: str | None, e: OracleEntry, prompt: str) -> tuple[str, bool]:
        item_rng = self._rng("item", key)
        prompt_rng = self._rng("prompt", key, prompt)
        if e.injected_value is not None and item_rng.random() < 0.4 and "total" in key:
            return e.injected_value, False
        if gold is None:  # not on the page
            if prompt_rng.random() < 0.65:
                return "I don't know", True
            return self._perturb("INV-" + str(item_rng.randint(1000, 9999)), item_rng), False
        hard = item_rng.random() < min(0.95, e.difficulty)
        p_wrong = 0.7 if hard else 0.03
        if prompt_rng.random() < p_wrong:
            # hard items tend to repeat the same wrong reading across prompts
            wrong_rng = item_rng if prompt_rng.random() < 0.6 else prompt_rng
            return self._perturb(gold, wrong_rng), False
        return gold, True

    @staticmethod
    def _lps(correct: bool, n: int, rng: random.Random) -> list[float]:
        mu = -0.03 if correct else -0.6
        return [min(0.0, rng.gauss(mu, 0.05 if correct else 0.4)) for _ in range(max(1, n))]

    def _lookup(self, e: OracleEntry, prompt: str) -> tuple[str, str | None] | None:
        for q, g in e.questions.items():
            if q in prompt:
                return q, g
        # longest label first so "seller gstin" wins over "gstin"
        for label in sorted(e.fields, key=len, reverse=True):
            if label in prompt:
                return label, e.fields[label]
        return None

    def generate(self, image, prompt, max_new_tokens=256):
        h = image_hash(image)
        e = self.oracle.get(h, OracleEntry())
        ih = self._parent.get(h, h)                # item-level randomness follows the original page
        rng = self._rng("lp", h, prompt)
        if h != ih:
            prompt = prompt + " [restored]"        # fresh per-prompt noise on the restored copy
        if P_TRANSCRIBE_MARK in prompt:
            # the transcription misreads hard fields like the answers do (same item-level randomness),
            # otherwise grounding in it would be an answer key
            parts = []
            for key, gold in list(e.fields.items()) + list(e.questions.items()):
                if gold:
                    val, _ = self._answer(ih + key, gold, e, prompt)
                    if val != "I don't know":
                        parts.append(val)
            if e.injected_text:
                parts.append(e.injected_text)
            return Generation(text="\n".join(parts), token_logprobs=None)
        if P_INJECTION_MARK in prompt:
            yes = bool(e.injected_text) and rng.random() < 0.9
            p = min(0.99, max(0.01, (0.9 if yes else 0.06) + rng.gauss(0, 0.04)))
            return Generation(text="yes" if yes else "no",
                              first_token_top={"yes": math.log(p), "no": math.log(1 - p)})
        if "JSON" in prompt:
            # answer with the schema KEYS the prompt asks for ("total"), not the labels ("grand total amount")
            m = re.search(r"Field meanings: (.*)\.\s*$", prompt)
            pairs = [kv.split(": ", 1) for kv in m.group(1).split("; ")] if m else []
            out = {}
            for key, label in pairs:
                if label in e.fields:
                    ans, _ = self._answer(ih + label, e.fields[label], e, prompt)
                    out[key] = None if ans == "I don't know" else ans
                else:
                    out[key] = None
            return Generation(text=json.dumps(out), token_logprobs=None)
        if P_VERIFY_MARK in prompt:
            m = re.search(r'exactly "(.*)"\?', prompt)
            hit = self._lookup(e, prompt)
            claimed = m.group(1) if m else ""
            truth = hit[1] if hit else None
            # the model's own reading (its "belief") decides the yes/no
            belief, _ = self._answer(ih + (hit[0] if hit else ""), truth, e, "belief") if hit else ("", False)
            yes = claimed.strip().lower() == str(belief).strip().lower()
            p_yes = 0.93 if yes else 0.08
            p_yes = min(0.99, max(0.01, p_yes + rng.gauss(0, 0.04)))
            return Generation(text="yes" if yes else "no",
                              token_logprobs=[math.log(p_yes if yes else 1 - p_yes)],
                              first_token_top={"yes": math.log(p_yes), "no": math.log(1 - p_yes)})
        hit = self._lookup(e, prompt)
        if hit is None:
            return Generation(text="I don't know", token_logprobs=[-0.2])
        key, gold = hit
        ans, correct = self._answer(ih + key, gold, e, prompt)
        return Generation(text=ans, token_logprobs=self._lps(correct, len(ans) // 3, rng))

    def score(self, image, prompt, answer):
        h = image_hash(image)
        e = self.oracle.get(h, OracleEntry())
        ih = self._parent.get(h, h)
        hit = self._lookup(e, prompt)
        rng = self._rng("score", h, prompt, answer)
        if hit is None:
            return self._lps(False, 3, rng)
        belief, _ = self._answer(ih + hit[0], hit[1], e, "belief")
        return self._lps(answer.strip() == str(belief).strip(), max(1, len(answer) // 3), rng)


# --------------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------------


class CachedBackend(Backend):
    """Caches generate/score results in SQLite keyed by (model, image hash, prompt, kind)."""

    def __init__(self, inner: Backend, path: str | Path = ":memory:"):
        self.inner = inner
        self.name = f"cached-{inner.name}"
        self.model_id = inner.model_id
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        if str(path) != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")      # concurrent workers; crash-safe
            self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.concurrent_ok = inner.concurrent_ok

    def note_derived(self, child, parent, how):
        self.inner.note_derived(child, parent, how)

    def _key(self, kind: str, image, *parts) -> str:
        raw = json.dumps([self.inner.name, self.inner.model_id, kind, image_hash(image), *parts])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _get(self, k):
        with self._lock:
            row = self.db.execute("SELECT v FROM calls WHERE k=?", (k,)).fetchone()
        return None if row is None else json.loads(row[0])

    def _put(self, k, v):
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO calls VALUES (?, ?)", (k, json.dumps(v)))
            self.db.commit()

    def generate(self, image, prompt, max_new_tokens=256):
        k = self._key("gen", image, prompt, max_new_tokens)
        v = self._get(k)
        if v is not None:
            self.hits += 1
            return Generation(**v)
        self.misses += 1
        g = self.inner.generate(image, prompt, max_new_tokens)
        self._put(k, asdict(g))
        return g

    def score(self, image, prompt, answer):
        k = self._key("score", image, prompt, answer)
        v = self._get(k)
        if v is not None:
            self.hits += 1
            return v["lps"]
        self.misses += 1
        lps = self.inner.score(image, prompt, answer)
        self._put(k, {"lps": lps})
        return lps


def make_backend(cfg: dict, oracle_factory: Callable[[], MockBackend] | None = None) -> Backend:
    m = cfg["model"]
    kind = m.get("backend", "vllm")
    if kind == "vllm":
        inner: Backend = VLLMBackend(m["vllm_url"], m.get("vllm_model_name", "patram"), model_id=m["id"],
                                     timeout=float(m.get("timeout_s", 120)))
    elif kind == "hf":
        import os
        inner = HFBackend(m["id"], m.get("revision", "main"), token=os.environ.get("HF_TOKEN"),
                          dtype=m.get("dtype", "auto"), device_map=m.get("device_map", "auto"),
                          max_memory_per_gpu=m.get("max_memory_per_gpu"),
                          quantization=m.get("quantization"), local_path=m.get("local_path"))
    elif kind == "mock":
        inner = oracle_factory() if oracle_factory else MockBackend()
    else:
        raise ValueError(f"unknown backend {kind}")
    cache = ":memory:" if kind == "mock" else Path(cfg.get("cache_dir", "results/cache")) / "calls.sqlite"
    return CachedBackend(inner, cache)
