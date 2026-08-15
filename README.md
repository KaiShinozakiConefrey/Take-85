# TAKE 85 — Testing Audiovisual filmmaKer's intEnt across 85 Hours of Film

A benchmark evaluating directorial intent understanding across three input
modalities — visual captions, audio analysis (music/SFX), and subtitles —
covering 398 short films from SF20K (~85 hours of footage).

This repository is the camera-ready code release: the **synthesis** pipeline
(`run.py`) is a runnable CLI, while ground-truth generation and judging exist
as library code (`pipeline/master_qa.py`, `pipeline/answer_judgement.py`,
`metrics/`) without a bundled CLI driver — see [Known gaps](#known-gaps--todo).

## Structure

```
config/
├── paths.yaml              # shared input file paths (captions/audio/subtitles/frames) — blank template, fill in your paths
├── master_config.yaml      # ground-truth generation config (llm block + inputs + metadata_path)
├── model_mistral_local.yaml# example model config (in-process transformers backend)
├── metric_graded.yaml      # 1-5 graded judge config
└── metric_checklist.yaml   # claim-checklist judge config
data/
└── qa_pool/
    ├── simple.json          # 1,194 questions (3/film) — fixed templates, category "simple"
    ├── medium.json          # 3,582 questions (9/film) — fixed templates, category "specific"
    └── test_set_small.json  # per-film metadata (title, intent_sentences, has_audio_intent,
                              #   has_visual_intent, intent_score, duration) — source material for
                              #   ground-truth/hard-QA generation, referenced via metadata_path
inputs/                     # modality loaders: captions.py, audio2t.py (+ load_subtitles), frames.py
llms/                       # LLM wrappers, lazy-loaded via a type registry:
                             #   mistral (in-process transformers), mistral_vllm (OpenAI-compatible
                             #   vLLM endpoint), qwen, claude, gemini
metrics/                    # judge implementations: llm_judge (binary), llm_judge_graded (1-5), checklist
pipeline/                   # answer_synthesis.py (used by run.py), answer_judgement.py,
                             # master_qa.py (ground-truth + hard-QA prompt building)
run.py                      # SYNTHESIS entrypoint (predictions only, no judging)
website/                    # static project page (Nerfies-based) + paper PDF (website/static/Take85.pdf)
```

`results/` (run outputs) is not checked in — `run.py` creates it on demand.

## Pipeline

```
1. (library only) pipeline/master_qa.py  →  builds ground-truth / hard-QA prompts from
                                              data/qa_pool/test_set_small.json + captions/audio2t
2. run.py                                 →  SYNTHESIS: model-under-test answers each question
                                              (predictions only, writes to results/)
3. (library only) metrics/ + pipeline/answer_judgement.py
                                           →  JUDGING: score predictions against ground truth
```

Synthesis and judging are architecturally decoupled — `run.py` never calls a
judge, so synthesis runs fast and any metric can be (re)applied later without
re-running the model under test. Only the synthesis step ships with a CLI in
this release; steps 1 and 3 are available as importable modules.

## Running synthesis

Configs are composed from parts rather than one YAML per experiment. First,
fill in `config/paths.yaml` (checked in as a blank template) with your local
paths to captions/audio/sfx/subtitles/frames and the QA pool directory:

```yaml
captions_path:  "/path/to/SF20K/captions.parquet"
audio_path:     "/path/to/SF20K/audio_splits/audio_flamingo_analysis.json"
sfx_path:       "/path/to/SF20K/audio_splits/sfx_flamingo_analysis.json"
subtitles_path: "/path/to/SF20K/subtitles.parquet"
frames_dir:     "/path/to/SF20K/keyframes"
n_frames:       20
qa_pool_dir:    "data/qa_pool"
```

Then run:

```bash
python run.py --model config/model_mistral_local.yaml \
              --inputs captions,subtitles,audio2t \
              --difficulty simple \
              --workers 1
```

- `--inputs` — comma-separated: `captions`, `subtitles`, `audio2t`, `frames`, or `all`
  (aliases: `audio`→`audio2t`, `subs`→`subtitles`)
- `--difficulty` — `simple`, `medium`, or `all` (`hard` is a valid choice but no
  `hard.json` is checked in yet — it would need to be generated first, see below)
- `--workers` — concurrency. Use >1 only for API/server-backed models
  (`gemini`, `claude`, `mistral_vllm`); keep at 1 for `mistral` (in-process, no batching)
- `--sample` — first 5 films only, writes to a separate `_sample.json`
- `--dry-run` — prints full prompts + **token counts per film** (checks against
  `max_model_len` in the model config if set, using the model's real tokenizer
  when `model_path` is set), no API calls, no files written
- `--resume --out <existing file>` — fills gaps in an existing run
- `--allow-missing` — proceed even if a film's input is empty (default: hard-stops)

Output auto-names from the parts:
`results/<model>_<inputs>_<difficulty>_<timestamp>.json`

### Models

`config/model_mistral_local.yaml` is the only example config checked in
(in-process transformers, requires `model_path` to be filled in). The other
backends registered in `llms/__init__.py` — `mistral_vllm`, `qwen`, `claude`,
`gemini` — work the same way but need their own `config/model_<name>.yaml`;
see each wrapper's docstring in `llms/` for the expected keys (e.g.
`llms/mistral_vllm.py` documents starting a vLLM OpenAI-compatible server and
pointing `base_url` at it).

## Judging (library only)

Three metrics exist under `metrics/`, none of which require the reference
wording to match exactly — they check whether the *information* matches:

| Metric | Config | Scale | Notes |
|---|---|---|---|
| Binary (`llm_judge`) | — | pass/fail | matches SF20K's protocol |
| Graded (`llm_judge_graded`) | `metric_graded.yaml` | 1–5 | information-equivalence rubric, not reference-reproduction |
| Checklist | `metric_checklist.yaml` | fraction of claims matched | reference decomposed into atomic claims, cached via `claim_cache` path in the config |

Call `pipeline.answer_judgement.judge_answer(question, reference, prediction, metric)`
with a metric loaded via `metrics.load_metric(config)`. No CLI driver ships in
this release — see [Known gaps](#known-gaps--todo).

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

`data/qa_pool/test_set_small.json` uses a different, per-film schema (one
record per film: `video_id`, `title`, `intent_sentences`, `has_audio_intent`,
`has_visual_intent`, `intent_score`, `duration`) — it's source material for
ground-truth/hard-QA generation, not a QA pool itself.

## Adding a new LLM
1. Add a class in `llms/` implementing `.generate()` (and `.generate_structured()` for vision/system-prompt support)
2. Register it in `llms/__init__.py` (lazy-loaded — only imports the SDK it needs)
3. Add `config/model_<name>.yaml`

## Adding a new metric
1. Add a class in `metrics/` extending `BaseMetric`, implementing `.judge(question, reference, prediction) -> dict`
2. Register it in `metrics/__init__.py`
3. Add `config/metric_<name>.yaml`

## Known gaps / TODO

- `config/paths.yaml` and `config/master_config.yaml`'s data paths are
  machine-specific placeholders — fill them in for your own SF20K checkout
  before running anything.
