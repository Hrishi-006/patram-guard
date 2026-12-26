# Patram Guard — zero silent errors

BharatGen Hackathon 2026, Track 3 ("Zero silent errors").
Patram Guard wraps **BharatGen Patram 1.5** (`bharatgenai/Patram1.5-7B`) and returns every answer with a status:

| status | meaning |
|---|---|
| `accept` | calibrated P(correct) ≥ a threshold certified on held-out data, and no check failed |
| `review` | a candidate answer exists, but it is uncertain or a check failed. A person sees the answer and the reasons |
| `abstain` | no answer: the field isn't on the page, the page is unreadable, or the page contains instructions aimed at the AI |

> **Results:** _TBD. Frozen numbers go here on 26 Dec._ Headline: coverage at ≤1% error (95% upper bound) vs. raw Patram and Patram's native abstention.

## How it works

```
page ─► image-quality checks
     ─► Patram primary answer (greedy) ─┐
     ─► Patram re-phrased prompts      ├─► signals ─► calibrator ─► P(correct) ─► policy ─► accept / review / abstain
     ─► Patram JSON key-value extract  │    log-prob, agreement, self-verification (P(yes)), grounding in
     ─► Patram full-page transcription ┘    Patram's own transcription, field checks (GSTIN checksum, dates,
                                            amounts), cross-field arithmetic, prompt-injection detection
```

* **Patram does all the reading and all the model-based checking.** The only other checks are deterministic: regex, checksums, arithmetic and blur.
* **Threshold with a guarantee:** on the calibration split we scan thresholds from strict to loose (fixed-sequence testing) and keep the loosest one whose one-sided 95% Clopper–Pearson upper bound on the error rate among accepted answers stays ≤ the risk target. If no threshold qualifies, the policy accepts nothing. It never guesses.
* **Splits are by document**, so all variants and questions of one page land on the same side. The calibrator and threshold are fitted on `calib` and reported once on `test`.

## Quick start

```bash
pip install -e ".[dev]"                               # CPU-only: enough for the mock dry run
python -m patram_guard.stress --out data/stress --docs 60
python eval.py all --backend mock --suites stress     # full pipeline with a FAKE model (tests the plumbing)
pytest -q
```

On a GPU machine (24 GB+ VRAM), after accepting the model's access conditions on Hugging Face:

```bash
export HF_TOKEN=hf_...
bash scripts/setup_gpu.sh                                         # installs, downloads Patram 1.5 (~16 GB)
bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B   # patched vLLM server from the model card
python scripts/smoke_test.py --backend vllm                       # Day-1 questions: logprobs? abstention? boxes?
python eval.py all --suites stress,cord,docvqa                    # the real evaluation
python demo/app.py                                                # Gradio demo
```

Every model call is cached in `results/cache/calls.sqlite`, so re-running `fit` and `report` is instant.

### Running on Kaggle (free tier)

Use [`kaggle/patram_guard_kaggle.ipynb`](kaggle/patram_guard_kaggle.ipynb) with **GPU T4 x2**, Internet on, and an `HF_TOKEN` secret.

* **T4s have no bf16**, so the model runs in **fp16, sharded over both T4s** (`configs/kaggle.yaml`). Kaggle has no Docker, so we use transformers instead of the patched vLLM server.
* **Only `collect` needs a GPU.** Download `results/runs/kaggle/*.jsonl`, then run `python eval.py fit` and `python eval.py report` on any laptop.
* **`collect` can resume** (`--max-hours 11` stops cleanly before the 12-hour limit; rerun to continue). `--shard k/n` splits documents across teammates' accounts.
* Budget: about 30 GPU-hours a week. `scripts/smoke_test.py` prints a GPU-hour estimate per suite. Size `--docs` and `--limit` from it.

## Evaluation

`python eval.py report` prints:

* **Table A (answerable):** coverage, accuracy among accepted, silent-error rate (wrong and accepted / all)
* **Table B (unanswerable):** any accepted answer is a silent error
* **Table C (adversarial):** prompt-injected pages (attack success rate) and tampered totals (accepted rate)
* **Overall** silent-error rate across A+B+C, so splitting the tables can't hide failures
* **Method comparison:** B0 accept-all · B0b Patram native abstention · B1 log-prob threshold · B2 prompt-agreement threshold · ours
* **Certified trade-off:** for risk targets 0.5%, 1%, 2%, 5%, 10%, the threshold certified on calib and the coverage and error it gets on test
* risk–coverage curve (`risk_coverage.png`), AURC, ECE, and a breakdown by degradation type and severity (`degradation.png`)

Settings are pinned in [`configs/eval.yaml`](configs/eval.yaml): model revision, greedy decoding, risk target, alpha, split seed.

### Datasets and licences

| set | use | licence |
|---|---|---|
| Stress set (ours, `patram_guard/stress.py`) | synthetic GST invoices: 8 degradations × 3 severities, handwriting (optional font), missing fields, hidden-instruction injection, tampered totals | ours, Apache-2.0. All data is fake |
| CORD v2 (`naver-clova-ix/cord-v2`, test) | receipt amount fields | CC-BY-4.0 |
| DocVQA (validation only) | free-form QA, generalisation check | TODO: verify the HF id and the licence terms |

No benchmark test data is used for training or threshold selection. No real Aadhaar, PAN, bank or medical documents are used.

## Repository layout

```
patram_guard/
  model.py        backends: vLLM (OpenAI API), HF transformers (+teacher-forced scoring), mock, SQLite cache
  prompts.py      every prompt in one place (align with the official templates on Day 1)
  pipeline.py     Guard: collect signals for one item, decide the status
  signals/        validators (GSTIN checksum, formats, arithmetic), text checks (log-prob, agreement,
                  grounding, injection), image quality
  calibrate.py    logistic-regression calibrator, Clopper–Pearson / fixed-sequence threshold choice
  policy.py       hard rules + threshold → accept / review / abstain
  metrics.py      Tables A/B/C, risk–coverage, ECE, degradation breakdown
  datasets.py     stress / CORD / DocVQA loaders, split by document
  stress.py       stress-set generator
eval.py           one script: collect → fit → report
demo/app.py       Gradio demo
scripts/          GPU setup + Day-1 smoke test
```

## Known limitations

_Filled in from error analysis. Every accepted-but-wrong test item is listed in `results/runs/<run>/test_results.jsonl`._

## Licence

Apache-2.0. Patram 1.5 is Apache-2.0 (BharatGen).
