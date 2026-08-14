from .base import BaseLLM
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class QwenLLM(BaseLLM):
    def __init__(self, config: dict):
        super().__init__(config)
        self._name = config.get("model_name", "qwen")
        self.model_path = config["model_path"]
        self.max_new_tokens = config.get("max_new_tokens", 512)
        self.tokenizer = None
        self.model = None

    @property
    def name(self) -> str:
        return self._name

    def _load(self):
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )

    def generate(self, prompt: str) -> str:
        self._load()
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return decoded[len(prompt):].strip()