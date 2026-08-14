from .base import BaseLLM
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch


class MistralLLM(BaseLLM):
    def __init__(self, config: dict):
        super().__init__(config)
        self._name = config.get("model_name", "mistral")
        self.model_path = config["model_path"]
        self.max_new_tokens = config.get("max_new_tokens", 512)
        self.tokenizer = None
        self.model = None

    @property
    def name(self) -> str:
        return self._name

    def _load(self):
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, fix_mistral_regex=True)

            kwargs = {"device_map": self.config.get("device_map", "auto")}
            if self.config.get("quantize") == "4bit":
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                kwargs["torch_dtype"] = torch.float16

            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)

    def generate(self, prompt: str) -> str:
        self._load()
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        decoded = self.tokenizer.decode(output[0], skip_special_tokens=True)
        result = decoded[len(prompt):].strip()

        del inputs, output
        torch.cuda.empty_cache()

        return result