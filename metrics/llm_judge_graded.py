import re
from .base import BaseMetric
from llms import load_llm

GRADED_PROMPT = """\
You are evaluating the quality of a predicted answer against a reference answer \
for a question about a short film.

Grade only on whether the factual content of the reference is conveyed by the \
prediction. Ignore differences in phrasing, tone, length, or confidence — a \
verbose or confident-sounding prediction is not automatically better than a \
terse one.

Treat the reference answer as a set of distinct claims. Score based on how many \
of those claims the prediction correctly conveys:
5 - Conveys all key claims in the reference; nothing important is missing.
4 - Conveys most key claims; one minor claim is missing or slightly off.
3 - Conveys some key claims but misses at least one important claim, or gets a \
claim partially wrong.
2 - Conveys at most one key claim; largely misses the reference's content.
1 - Conveys none of the reference's claims, is unrelated, or is incorrect.

If the predicted answer declines to answer, states that the information is \
unavailable or cannot be determined, or otherwise fails to make a substantive \
claim about the question, score it 1 — regardless of how reasonable or honest \
that refusal sounds, and regardless of phrasing ("not enough information", \
"cannot be determined", "impossible to say", etc). A non-answer conveys none of \
the reference's information and must never be scored 3 or higher.

Examples:

Question: What motivates the protagonist's final decision?
Reference answer: She returns to confront her father because she realizes \
running away only delays the reckoning, and because she wants her brother to \
see her stand up for once instead of fleeing.
Predicted answer: The film's audio does not provide enough information to \
determine her motivation.
Score: 1

Question: What motivates the protagonist's final decision?
Reference answer: She returns to confront her father because she realizes \
running away only delays the reckoning, and because she wants her brother to \
see her stand up for once instead of fleeing.
Predicted answer: She goes back to face her father because she's tired of \
running from the problem.
Score: 3

Question: What motivates the protagonist's final decision?
Reference answer: She returns to confront her father because she realizes \
running away only delays the reckoning, and because she wants her brother to \
see her stand up for once instead of fleeing.
Predicted answer: She confronts her father because she knows avoiding him \
won't solve anything, and she wants to model courage for her younger brother.
Score: 5

Now grade the actual question below. Think it through privately — do not show \
your reasoning — then respond with ONLY a single digit from 1 to 5 and nothing \
else. Do not restate the rubric, do not add any words before or after the digit.

Question: {question}
Reference answer: {reference}
Predicted answer: {prediction}
"""


class LLMJudgeGraded(BaseMetric):
    def __init__(self, config: dict, synthesis_llm=None):
        super().__init__(config)
        llm_config = config["llm"]
        if llm_config.get("type") == "gemini":
            if llm_config.get("disable_thinking"):
                raise ValueError(
                    "Gemini judge must not run with disable_thinking=True — "
                    "grading quality depends on thinking mode being on."
                )
            if llm_config.get("thinking_level") is None and llm_config.get("thinking_budget") is None:
                llm_config = {**llm_config, "thinking_level": "low"}
        self.llm = load_llm(llm_config)
        self.pass_threshold = config.get("pass_threshold", 3)

    @property
    def name(self) -> str:
        return f"llm_judge_graded_{self.llm.name}"

    def judge(self, question: str, reference: str, prediction: str) -> dict:
        prompt = GRADED_PROMPT.format(
            question=question,
            reference=reference,
            prediction=prediction,
        )
        raw = self.llm.generate(prompt).strip()

        # Extract first integer 1-5 from the response
        match = re.search(r'[1-5]', raw)
        score = int(match.group()) if match else None
        correct = (score is not None and score >= self.pass_threshold)

        return {"correct": correct, "score": score, "raw": raw}