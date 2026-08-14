import json
import re
from .base import BaseMetric
from llms import load_llm


EXTRACT_SYSTEM = """\
You are decomposing a reference answer into a checklist of discrete, atomic factual claims.
Each claim should capture exactly one verifiable point. Keep claims concise.
Respond with the claims only, one per line — no preamble, no numbering, no bullets, no markdown fences.
"""

EXTRACT_USER = """\
Question: {question}
Reference answer: {reference}

Decompose the reference answer into a list of atomic claims (typically 2-5).
Output ONE claim per line, with nothing else — no numbering, no bullets, \
no JSON, no markdown formatting, return as plain text. If a claim includes a direct quote from \
the reference (e.g. a line of dialogue or lyric), preserve the quoted text \
exactly as written; quotation marks are fine since each claim is its own \
plain-text line.
"""


CHECK_SYSTEM = """\
You are checking which claims from a checklist are supported by a predicted answer.
A claim is supported if the predicted answer expresses the same point, allowing for \
paraphrase and synonyms. A claim is NOT supported if the prediction omits it or contradicts it.
Respond only with a JSON array of booleans — no preamble, no markdown fences.
"""

CHECK_USER = """\
Predicted answer: {prediction}

Checklist:
{checklist}

For each numbered claim, decide whether the predicted answer supports it.
Return a JSON array of booleans in the same order as the claims, \
e.g. [true, false, true].
"""


def _parse_json(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(cleaned)


def _parse_claim_lines(raw: str) -> list[str]:
    """
    Parses the newline-delimited claim extraction output. No JSON involved,
    so quoted dialogue in a claim never breaks parsing. Strips accidental
    numbering/bullets the model may add despite instructions.
    """
    lines = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip leading "1. " / "- " / "* " if the model added them anyway
        line = re.sub(r"^\s*(\d+[.)]|[-*])\s+", "", line)
        if line:
            lines.append(line)
    return lines


class ChecklistMetric(BaseMetric):
    """
    Decomposes each reference into atomic claims, then scores predictions by the
    fraction of claims they support. Claims are cached to disk so extraction only
    runs once per (question, reference) pair.
    """
    def __init__(self, config: dict):
        super().__init__(config)
        self.llm            = load_llm(config["llm"])
        self.pass_threshold = config.get("pass_threshold", 0.5)  # fraction of claims to count as "correct"
        self.cache_path     = config.get("claim_cache", "results/claim_cache.json")
        self._cache         = self._load_cache()

    @property
    def name(self) -> str:
        return f"checklist_{self.llm.name}"

    def _load_cache(self) -> dict:
        if self.cache_path and __import__("os").path.exists(self.cache_path):
            with open(self.cache_path) as f:
                return json.load(f)
        return {}

    def _save_cache(self):
        if self.cache_path:
            import os
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            with open(self.cache_path, "w") as f:
                json.dump(self._cache, f, indent=2, ensure_ascii=False)

    def _extract_claims(self, question: str, reference: str) -> list[str]:
        cache_key = f"{question}|||{reference}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        prompt = EXTRACT_USER.format(question=question, reference=reference)
        raw    = self.llm.generate_structured(EXTRACT_SYSTEM, prompt) \
                 if hasattr(self.llm, "generate_structured") else self.llm.generate(EXTRACT_SYSTEM + "\n\n" + prompt)
        try:
            claims = _parse_claim_lines(raw)
        except Exception:
            claims = []

        self._cache[cache_key] = claims
        self._save_cache()
        return claims

    def judge(self, question: str, reference: str, prediction: str) -> dict:
        claims = self._extract_claims(question, reference)
        if not claims:
            return {"correct": False, "score": 0.0, "n_claims": 0, "n_matched": 0, "raw": "no claims extracted"}

        checklist = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
        prompt = CHECK_USER.format(prediction=prediction, checklist=checklist)
        raw    = self.llm.generate_structured(CHECK_SYSTEM, prompt) \
                 if hasattr(self.llm, "generate_structured") else self.llm.generate(CHECK_SYSTEM + "\n\n" + prompt)

        try:
            flags = _parse_json(raw)
            flags = [bool(x) for x in flags][:len(claims)]
        except Exception:
            flags = []

        n_matched = sum(flags)
        n_claims  = len(claims)
        score     = n_matched / n_claims if n_claims else 0.0
        correct   = score >= self.pass_threshold

        return {
            "correct":    correct,
            "score":      score,
            "n_claims":   n_claims,
            "n_matched":  n_matched,
            "claims":     claims,
            "claim_hits": flags,
            "raw":        raw,
        }