from .llm_judge import LLMJudge
from .llm_judge_graded import LLMJudgeGraded
from .checklist import ChecklistMetric

METRIC_REGISTRY = {
    "llm_judge": LLMJudge,
    "llm_judge_graded": LLMJudgeGraded,
    "checklist": ChecklistMetric
}

def load_metric(config: dict):
    key = config["type"]
    if key not in METRIC_REGISTRY:
        raise ValueError(f"Unknown metric type '{key}'. Available: {list(METRIC_REGISTRY)}")
    return METRIC_REGISTRY[key](config)