from abc import ABC, abstractmethod


class BaseMetric(ABC):
    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def judge(self, question: str, reference: str, prediction: str) -> dict:
        """
        Returns a dict with at minimum:
            { "correct": bool, "raw": <anything> }
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...