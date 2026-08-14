"""
Mistral (or any model) served via a vLLM OpenAI-compatible endpoint.

Start the server separately, e.g.:
    CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/Mistral-Small-24B-Instruct-2501 \
        --served-model-name mistral-small-24b \
        --max-model-len 8192 --port 8000

Then point the run config's llm block at:
    type: "mistral_vllm"
    model_name: "mistral-small-24b"
    base_url: "http://localhost:8000/v1"
    max_new_tokens: 256
"""
from openai import OpenAI
from .base import BaseLLM


class MistralVLLM(BaseLLM):
    def __init__(self, config: dict):
        super().__init__(config)
        self._name      = config.get("model_name", "mistral-small-24b")
        self.max_tokens = config.get("max_new_tokens", 256)
        self.base_url   = config.get("base_url", "http://localhost:8000/v1")
        self.client     = OpenAI(base_url=self.base_url, api_key="dummy")

    @property
    def name(self) -> str:
        return self._name

    def generate(self, prompt: str) -> str:
        resp = self.client.completions.create(
            model=self._name,
            prompt=prompt,
            max_tokens=self.max_tokens,
            temperature=0.0,
        )
        return resp.choices[0].text.strip()