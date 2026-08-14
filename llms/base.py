from abc import ABC, abstractmethod


class BaseLLM(ABC):
    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a response given a prompt."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier used in results output."""
        ...