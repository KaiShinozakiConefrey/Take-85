from metrics.base import BaseMetric


def judge_answer(
    question: str,
    reference: str,
    prediction: str,
    metric: BaseMetric,
) -> dict:
    return metric.judge(question, reference, prediction)