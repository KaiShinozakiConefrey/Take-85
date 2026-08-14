import json

# ── Shared context block ──────────────────────────────────────────────────────

def _build_context_block(film: dict, captions: str, audio2t: str, subtitles: str = "") -> str:
    return f"""\
Film: {film.get('title', film['video_id'])}

[Directorial Intent Summary]
{film.get('intent_sentences', 'N/A')}

[Visual Captions]
{captions or 'N/A'}

[Audio Analysis]
{audio2t or 'N/A'}

[Subtitles]
{subtitles or 'N/A'}"""


def _parse_json(raw: str) -> dict | list:
    """Parse JSON, stripping accidental markdown fences."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(cleaned)


# ── Answer generation (simple / medium — questions driven by the QA file) ─────

ANSWER_SYSTEM_PROMPT = """\
You are an expert film analyst generating ground-truth answers for a benchmark \
evaluating directorial intent in short films. Answer each question accurately \
and concisely (1-3 sentences).
Respond only with a JSON object — no preamble, no markdown fences.
"""

ANSWER_USER_PROMPT = """\
{context}

Answer each of the following numbered questions about this film in 1-3 sentences each.
Return a JSON object where each key is the question number as a string ("1", "2", ...) \
and each value is the answer to that question.

Questions:
{questions_block}
"""


def build_master_prompt(film: dict, captions: str, audio2t: str, questions: list[dict], subtitles: str = "") -> tuple[str, str]:
    context = _build_context_block(film, captions, audio2t, subtitles)
    questions_block = "\n".join(
        f"{i+1}. {q['question']}" for i, q in enumerate(questions)
    )
    prompt = ANSWER_USER_PROMPT.format(context=context, questions_block=questions_block)
    return ANSWER_SYSTEM_PROMPT, prompt



def parse_answers(raw: str) -> dict:
    return _parse_json(raw)


def fill_answers(questions: list[dict], answers: dict) -> list[dict]:
    """
    Maps numbered answers back onto the question records by position.
    answers is expected to have keys "1", "2", ... matching question order.
    """
    for i, q in enumerate(questions):
        key = str(i + 1)
        if key in answers:
            q["answer"] = answers[key]
    return questions


# ── Hard QA generation ────────────────────────────────────────────────────────

HARD_SYSTEM_PROMPT = """\
You are an expert film analyst creating challenging benchmark questions about \
directorial intent in short films. Generate questions that require deep \
understanding of the specific film — not generic questions applicable to any film.
Respond only with a JSON array — no preamble, no markdown fences.
"""

HARD_USER_PROMPT = """\
{context}

Generate 3 challenging, film-specific questions about this film's directorial \
intent, along with accurate answers (1-3 sentences each).

Questions should probe specific choices: a particular scene, a recurring motif, \
a specific use of sound or color, a narrative structural decision, etc.

Return a JSON array of objects with keys "question" and "answer":
[
  {{"question": "...", "answer": "..."}},
  ...
]
"""


def build_hard_qa_prompt(film: dict, captions: str, audio2t: str) -> tuple[str, str]:
    context = _build_context_block(film, captions, audio2t)
    return HARD_SYSTEM_PROMPT, HARD_USER_PROMPT.format(context=context)


def parse_hard_qa(raw: str) -> list[dict]:
    return _parse_json(raw)