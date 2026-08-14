"""
Benchmark synthesis — composes its config from parts instead of one big YAML per run.

  --paths   config/paths.yaml        (stable input paths, shared)
  --model   config/model_X.yaml      (just the llm block)
  --inputs  captions,subtitles       (which modalities are ON, comma-separated)
  --difficulty simple                (which QA set)

Output auto-names from the parts, e.g.:
    results/mistral-small-24b_captions-subtitles_simple_<timestamp>.json

Usage:
    python run.py --model config/model_mistral_vllm.yaml --inputs captions,subtitles,audio2t --difficulty simple --workers 16
    python run.py --model config/model_gemini.yaml --inputs captions --difficulty medium --workers 8
    python run.py --model config/model_mistral.yaml --inputs all --difficulty simple    # 'all' = every modality
    (--sample / --dry-run / --resume all still work)
"""

import argparse
import json
import os
import sys
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inputs    import load_inputs, validate_input_files, MissingInputError
from llms      import load_llm
from pipeline.answer_synthesis import synthesize_answer, build_inputs_block

# Canonical input modalities and their config flag names
MODALITIES = ["captions", "subtitles", "audio2t", "frames"]
# Friendly aliases accepted on the CLI
ALIASES = {"audio": "audio2t", "audio_description": "audio2t", "subs": "subtitles"}


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_input_cfg(paths_cfg, active):
    """Assemble the input config dict from shared paths + the active modality set."""
    cfg = {
        "captions_path":  paths_cfg["captions_path"],
        "audio_path":     paths_cfg["audio_path"],
        "sfx_path":       paths_cfg.get("sfx_path"),
        "subtitles_path": paths_cfg["subtitles_path"],
        "frames_dir":     paths_cfg["frames_dir"],
        "n_frames":       paths_cfg.get("n_frames", 20),
    }
    for m in MODALITIES:
        cfg[m] = (m in active)
    return cfg


def parse_inputs_arg(inputs_arg):
    if inputs_arg.strip().lower() == "all":
        return set(MODALITIES)
    active = set()
    for tok in inputs_arg.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        tok = ALIASES.get(tok, tok)
        if tok not in MODALITIES:
            raise ValueError(f"Unknown input '{tok}'. Valid: {MODALITIES} (or aliases {list(ALIASES)})")
        active.add(tok)
    return active


def load_questions(difficulty, qa_pool_dir, max_q=None):
    files = ["simple.json", "medium.json", "hard.json"] if difficulty == "all" else [f"{difficulty}.json"]
    questions = []
    for fname in files:
        fpath = os.path.join(qa_pool_dir, fname)
        if not os.path.exists(fpath):
            print(f"[warn] QA file not found: {fpath}")
            continue
        with open(fpath) as f:
            questions.extend(json.load(f))
    if max_q:
        questions = questions[:max_q]
    return questions


def _sample_films(questions, n_films):
    seen = []
    for q in questions:
        if q["video_id"] not in seen:
            seen.append(q["video_id"])
        if len(seen) > n_films:
            break
    keep = set(seen[:n_films])
    return [q for q in questions if q["video_id"] in keep]


def _get_token_counter(model_cfg):
    """
    Returns a function text -> token_count. Tries to use the actual model's
    tokenizer for an accurate count; falls back to a rough word-based estimate
    if that's not available (e.g. API-only models, or transformers not installed).
    """
    model_path = model_cfg.get("model_path")  # only in-process wrappers have this
    if model_path:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_path, fix_mistral_regex=True)
            print(f"[token count] using real tokenizer from {model_path}\n")
            return lambda text: len(tok.encode(text))
        except Exception as e:
            print(f"[token count] could not load real tokenizer ({e}), falling back to estimate\n")

    # Rough estimate: ~4 chars/token is a standard approximation for English text
    print("[token count] no local tokenizer available — using ~4 chars/token estimate\n")
    return lambda text: max(1, len(text) // 4)


def run(paths_cfg, model_cfg, active_inputs, difficulty, out_path,
        resume=False, sample=False, dry_run=False, workers=1, allow_missing=False):

    input_cfg = build_input_cfg(paths_cfg, active_inputs)
    qa_cfg    = {"difficulty": difficulty, "qa_pool_dir": paths_cfg["qa_pool_dir"], "max_questions": None}

    # Fail fast if any requested input file/dir is missing
    validate_input_files(input_cfg)

    questions = load_questions(difficulty, paths_cfg["qa_pool_dir"])
    if sample or dry_run:
        questions = _sample_films(questions, 5)
        print(f"{'Dry-run' if dry_run else 'Sample'} mode: {len(questions)} questions from 5 films")

    llm = None if dry_run else load_llm(model_cfg)

    print(f"Inputs: {sorted(active_inputs)}  |  Difficulty: {difficulty}")
    print(f"Questions: {len(questions)}")
    if not dry_run:
        print(f"LLM: {llm.name}  (workers={workers})")
    print()

    if dry_run:
        count_tokens = _get_token_counter(model_cfg)

        films = {}
        for q in questions:
            films.setdefault(q["video_id"], []).append(q)

        total_tokens = 0
        max_tokens   = 0
        max_tok_film = None
        max_new      = model_cfg.get("max_new_tokens") or model_cfg.get("max_tokens") or 256
        ceiling      = model_cfg.get("max_model_len")  # optional, informational only

        for i, (vid, qs) in enumerate(films.items()):
            inputs = load_inputs(vid, input_cfg, strict=False)
            block  = build_inputs_block(inputs)
            nf     = len(inputs.get("frames", []))
            n_tok  = count_tokens(block)
            total_tokens += n_tok
            if n_tok > max_tokens:
                max_tokens, max_tok_film = n_tok, vid

            print(f"\n{'='*72}\nFILM [{i+1}/{len(films)}]: {vid}\n{'='*72}")
            print(f"INPUTS ({n_tok} tokens):\n{block}\n")
            print(f"[+ {nf} frames]" if nf else "[no frames]")
            print(f"\nQUESTIONS ({len(qs)}):")
            for q in qs:
                print(f"  - ({q.get('category')}) {q['question']}")

            if ceiling and (n_tok + max_new) > ceiling:
                print(f"  !! WARNING: {n_tok} + {max_new} (max_new_tokens) = "
                      f"{n_tok + max_new} exceeds configured max_model_len={ceiling}")

        avg_tokens = total_tokens / len(films) if films else 0
        print(f"\n{'='*72}")
        print(f"Token summary across {len(films)} sample film(s):")
        print(f"  total input tokens: {total_tokens}")
        print(f"  avg input tokens/film: {avg_tokens:.0f}")
        print(f"  max input tokens/film: {max_tokens}  ({max_tok_film})")
        if ceiling:
            headroom = ceiling - max_new
            flag = "  !! at/over ceiling" if max_tokens > headroom else "  OK"
            print(f"  configured max_model_len: {ceiling}  (usable input headroom: {headroom}){flag}")
        else:
            print(f"  (add 'max_model_len' to the model config YAML to check against a ceiling)")
        print(f"\nDry run complete.")
        return

    existing = {}
    if resume and os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        existing = {(r["video_id"], r["question"]): r for r in prev.get("results", [])}
        print(f"Resuming: {len(existing)} already processed")

    input_cache = {}
    cache_lock  = threading.Lock()

    def get_inputs(video_id):
        with cache_lock:
            if video_id in input_cache:
                return input_cache[video_id]
        inp = load_inputs(video_id, input_cfg, strict=not allow_missing)
        with cache_lock:
            input_cache[video_id] = inp
        return inp

    def process(q):
        try:
            inputs     = get_inputs(q["video_id"])
        except MissingInputError:
            raise   # hard stop: propagate to kill the run
        try:
            prediction = synthesize_answer(q["question"], inputs, llm)
            err        = None
        except Exception as e:
            prediction = ""; err = str(e)
        return {
            "video_id":   q["video_id"],
            "question":   q["question"],
            "category":   q.get("category"),
            "reference":  q["answer"],
            "prediction": prediction,
            "error":      err,
        }

    todo = [q for q in questions if (q["video_id"], q["question"]) not in existing]
    records = [existing[(q["video_id"], q["question"])]
               for q in questions if (q["video_id"], q["question"]) in existing]

    save_lock = threading.Lock()
    total = len(questions)

    def save():
        target = out_path
        if sample:
            base, ext = os.path.splitext(out_path); target = f"{base}_sample{ext}"
        output = {
            "run_at": datetime.utcnow().isoformat(),
            "config": {"qa": qa_cfg, "input": input_cfg, "llm": model_cfg},
            "n_total": len(records),
            "results": records,
        }
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

    if workers <= 1:
        for q in todo:
            try:
                records.append(process(q))
            except MissingInputError as e:
                save()
                print(f"\nABORTED: {e}")
                print("Fix the missing input or rerun with --allow-missing to skip such films.")
                sys.exit(1)
            print(f"[{len(records)}/{total}] {q['video_id']} | generated")
            save()
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(process, q): q for q in todo}
            since = 0
            try:
                for fut in as_completed(futures):
                    rec = fut.result()
                    with save_lock:
                        records.append(rec); since += 1
                        print(f"[{len(records)}/{total}] {rec['video_id']} | generated")
                        if since >= 20:
                            save(); since = 0
            except MissingInputError as e:
                # Save whatever completed, cancel the rest, then abort loudly
                with save_lock:
                    save()
                for f in futures:
                    f.cancel()
                print(f"\nABORTED: {e}")
                print("Fix the missing input or rerun with --allow-missing to skip such films.")
                sys.exit(1)
        save()

    save()
    final = out_path
    if sample:
        base, ext = os.path.splitext(out_path); final = f"{base}_sample{ext}"
    print(f"\nGenerated {len(records)} predictions\nSaved to {final}")


def auto_out_name(model_cfg, active_inputs, difficulty):
    model = model_cfg.get("model_name", model_cfg.get("type", "model"))
    inp   = "-".join(sorted(active_inputs)) if active_inputs else "none"
    ts    = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"results/{model}_{inp}_{difficulty}_{ts}.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths",      default="config/paths.yaml")
    parser.add_argument("--model",      required=True, help="Path to a model config YAML (llm block)")
    parser.add_argument("--inputs",     required=True, help="Comma-separated modalities, or 'all'")
    parser.add_argument("--difficulty", required=True, choices=["simple", "medium", "hard", "all"])
    parser.add_argument("--out",        default=None)
    parser.add_argument("--resume",     action="store_true")
    parser.add_argument("--sample",     action="store_true")
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--workers",    type=int, default=1)
    parser.add_argument("--allow-missing", action="store_true",
                        help="Skip films with empty inputs instead of erroring")
    args = parser.parse_args()

    paths_cfg     = load_yaml(args.paths)
    model_cfg     = load_yaml(args.model)
    active_inputs = parse_inputs_arg(args.inputs)

    out_path = args.out or auto_out_name(model_cfg, active_inputs, args.difficulty)

    run(paths_cfg, model_cfg, active_inputs, args.difficulty, out_path,
        resume=args.resume, sample=args.sample, dry_run=args.dry_run,
        workers=args.workers, allow_missing=args.allow_missing)