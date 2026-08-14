import re
from .base import BaseMetric
from llms import load_llm

JUDGE_PROMPT = """\
You are evaluating whether a predicted answer correctly answers a question, \
compared to a reference answer.

Question: {question}
Reference answer: {reference}
Predicted answer: {prediction}

Does the predicted answer match the reference answer in meaning? \
Consider synonyms and paraphrases as valid matches.
Reply with exactly one word: yes or no.
"""


class LLMJudge(BaseMetric):
    def __init__(self, config: dict):
        super().__init__(config)
        self.llm = load_llm(config["llm"])

    @property
    def name(self) -> str:
        return f"llm_judge_{self.llm.name}"

    def judge(self, question: str, reference: str, prediction: str) -> dict:
        prompt = JUDGE_PROMPT.format(
            question=question,
            reference=reference,
            prediction=prediction,
        )
        raw = self.llm.generate(prompt).strip().lower()
        # Accept "yes"/"no" anywhere in the first token in case the model is chatty
        correct = bool(re.search(r'\byes\b', raw))
        return {"correct": correct, "raw": raw}