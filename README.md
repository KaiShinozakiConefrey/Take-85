# TAKE 84 — Movie-Audio-Intention Benchmark

A benchmark evaluating directorial intent understanding across three input
modalities — visual captions, audio analysis (music/SFX), and subtitles —
covering 398 short films from SF20K (~84 hours of footage).

## Structure

```
Benchmark/
├── config/
│   ├── paths.yaml              # shared input file paths (captions/audio/subtitles/frames)
│   ├── model_*.yaml            # one per LLM (mistral, mistral_vllm, mistral_local, gemini, ...)
│   ├── metric_*.yaml           # binary / graded / checklist judge configs
│   └── master_config.yaml      # ground-truth generation config
├── data/
│   └── qa_pool/                # simple.json, medium.json, hard.json, sample_questions.json
├── inputs/                     # modality loaders (captions, audio2t+sfx, subtitles, frames)
├── llms/                       # LLM wrappers: mistral, mistral_vllm, mistral_local, qwen, claude, gemini
├── metrics/                    # judge implementations: llm_judge (binary), llm_judge_graded (1-5), checklist
├── pipeline/                   # answer_synthesis.py, answer_judgement.py, master_qa.py
├── results/                    # output JSONs + claim_cache.json + batch_state_*.json
├── run.py                      # SYNTHESIS entrypoint (predictions only, no judging)
├── generate_qa.py              # generates simple/medium/hard question stubs
├── generate_answers.py         # fills in ground-truth answers via the master LLM
├── rejudge.py                  # apply one metric to one results file (sequential)
├── judge_all.py                # apply metrics to all DONE/GAPS files (sequential)
├── submit_batch.py             # submit graded-judgement batches (Anthropic Batch API, async)
├── collect_batch.py            # collect a finished batch's results
├── list_batches.py             # check status of all pending batches
├── results_status.py           # CLI report: completion + per-category 0-100 scores
├── dashboard.py                # Flask dashboard: click-through run status + command generator
├── qa_validator.py             # Flask app: inspect QA + source inputs per film
├── gt_annotator.py             # Flask app: human 1-6 rating of ground-truth QA
├── diagnose_status.py          # debug tool: compares status logic across scripts
├── clear_graded.py             # wipe a metric's scores from results (for re-grading)
└── start_vllm.sh               # launches the vLLM server for fast Mistral inference
```

## Pipeline overview

```
1. generate_qa.py       →  data/qa_pool/{simple,medium,hard}.json  (questions, empty answers)
2. generate_answers.py  →  fills in ground-truth answers via Claude/Gemini + all 4 input channels
3. run.py                →  SYNTHESIS: model-under-test answers each question (predictions only)
4. rejudge.py / judge_all.py / submit_batch.py + collect_batch.py
                          →  JUDGING: score predictions against ground truth (separate step)
5. results_status.py / dashboard.py
                          →  view completion status + per-category 0-100 scores
```

Synthesis and judging are deliberately decoupled — `run.py` never calls a judge,
so synthesis runs fast and any metric can be (re)applied later without
re-running the model under test.

## 1. Generating ground truth

```bash
python generate_qa.py --difficulty simple   # fixed 3 questions/film, no LLM
python generate_qa.py --difficulty medium   # fixed 9 questions/film, no LLM
python generate_qa.py --difficulty hard     # Claude generates Q+A per film

python generate_answers.py --qa data/qa_pool/simple.json           # fill in answers
python generate_answers.py --qa data/qa_pool/simple.json --sample  # test on 5 films first
python generate_answers.py --qa data/qa_pool/simple.json --resume  # continue after interrupt
python generate_answers.py --qa data/qa_pool/simple.json --dry-run # preview prompts, no API calls
```

Ground truth uses **all four** input channels (captions + audio2t/SFX +
subtitles + frames) for maximum context — see `config/master_config.yaml`.

Each question has a `category`: `general`, `visual`, or `audio`.

## 2. Running the benchmark (synthesis)

Configs are composed from parts rather than one YAML per experiment:

```bash
python run.py --model config/model_mistral_vllm.yaml \
              --inputs captions,subtitles,audio2t \
              --difficulty simple \
              --workers 16
```

- `--inputs` — comma-separated: `captions`, `subtitles`, `audio2t`, `frames`, or `all`
  (aliases: `audio`→`audio2t`, `subs`→`subtitles`)
- `--workers` — concurrency. Use >1 only for API/vLLM-backed models
  (`gemini`, `claude`, `mistral_vllm`); keep at 1 for `mistral_local` (in-process, no batching).
- `--sample` — first 5 films only, writes to a separate `_sample.json`
- `--dry-run` — prints full prompts + **token counts per film** (checks against
  `max_model_len` in the model config if set), no API calls, no files written
- `--resume --out <existing file>` — fills gaps in an existing run
- `--allow-missing` — proceed even if a film's input is empty (default: hard-stops)

Output auto-names from the parts:
`results/<model>_<inputs>_<difficulty>_<timestamp>.json`

### Models
| Config | Backend | Notes |
|---|---|---|
| `model_mistral.yaml` | vLLM server | **default** — fast, concurrent. Start server first: `./start_vllm.sh` |
| `model_mistral_local.yaml` | in-process transformers | fallback, no server needed, `--workers 1` only |
| `model_mistral_vllm.yaml` | vLLM server | same as `model_mistral.yaml` |
| `model_gemini.yaml` | Gemini API | `gemini-3.5-flash` |

### Starting the vLLM server
```bash
./start_vllm.sh              # GPU 0, port 8000
./start_vllm.sh 1 8001       # GPU 1, port 8001
nohup ./start_vllm.sh > vllm.log 2>&1 &   # detached
```
`MAX_MODEL_LEN` is set from the measured token distribution across the medium
QA set (p99≈12.2k, max≈14.2k) — see the comment in `start_vllm.sh` before
changing it. Uses `--enforce-eager` to avoid a `torch.compile`/gcc dependency
that isn't available on all machines.

## 3. Judging

Three metrics, none of which require the reference wording to match exactly —
they check whether the *information* matches:

| Metric | Config | Scale | Notes |
|---|---|---|---|
| Binary | `metric_binary.yaml` | pass/fail | matches SF20K's protocol |
| Graded | `metric_graded.yaml` | 1–5 → rescaled 0–100 | **default** — information-equivalence rubric, not reference-reproduction |
| Checklist | `metric_checklist.yaml` | fraction of claims matched → 0–100 | reference decomposed into atomic claims once, cached in `results/claim_cache.json`, reused across every model/run |

### Sequential (small runs, immediate feedback)
```bash
python rejudge.py --results results/<file>.json --metric config/metric_graded.yaml --name graded
python judge_all.py --metrics graded checklist   # applies to every DONE/GAPS file
```

### Batched (large runs, 50% cheaper, async)
```bash
python submit_batch.py --metric config/metric_graded.yaml --name graded
# one independent batch PER results file — a credit shortfall mid-run doesn't
# affect files that already finished

python list_batches.py     # check progress; flags finished batches with "← collect"
python collect_batch.py --state results/batch_state_<file>_<batch_id>.json
```

Batch state files are self-contained (`batch_id`, `name`, `threshold`,
`id_map`) — safe across reboots/disconnects since nothing needs to stay running.

## 4. Viewing results

```bash
python results_status.py           # CLI: completion + per-category 0-100, only for FULLY graded files
python dashboard.py --port 8080    # Flask: click any cell for score breakdown + the exact command to run/resume it
python qa_validator.py             # Flask: inspect generated QA + all source inputs per film
python gt_annotator.py             # Flask: human 1-6 pass/fail rating of ground-truth quality
```

The dashboard's cells are color-coded by run status (green=DONE/GAPS,
yellow=PARTIAL, red=CORRUPT, white=no run) and clicking one shows the exact
`run.py` command to reproduce, resume, or newly generate that combination.

## QA Pool format

```json
{
  "video_id": "2p1YK2w8j38",
  "question": "How does the film use lighting to convey its directorial intent?",
  "answer": "...",
  "difficulty": "medium",
  "category": "visual"
}
```

## Adding a new LLM
1. Add a class in `llms/` implementing `.generate()` (and `.generate_structured()` for vision/system-prompt support)
2. Register it in `llms/__init__.py` (lazy-loaded — only imports the SDK it needs)
3. Add `config/model_<name>.yaml`

## Adding a new metric
1. Add a class in `metrics/` extending `BaseMetric`, implementing `.judge(question, reference, prediction) -> dict`
2. Register it in `metrics/__init__.py`
3. Add `config/metric_<name>.yaml`

## Known gaps / TODO
- Checklist metric is two-phase (extract claims, then check) — not yet supported
  by `submit_batch.py`, which assumes single-call metrics. Extraction must run
  via `rejudge.py`/`judge_all.py` first to populate the claim cache.
- `dashboard.py` silently drops results files whose `difficulty` isn't exactly
  `simple`/`medium`/`hard`, or whose input signature doesn't match one of the
  7 predefined rows — use `diagnose_status.py` to spot files missing from the grid.