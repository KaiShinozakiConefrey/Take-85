import os
import base64
from google import genai
from google.genai import types
from .base import BaseLLM

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class GeminiLLM(BaseLLM):
    def __init__(self, config: dict):
        super().__init__(config)
        self._name = config.get("model_name", "gemini-3.5-flash")
        self.max_tokens = config.get("max_tokens", 1024)

        # Thinking control differs by model generation:
        #   Gemini 3.x  -> thinking_level: "low" | "medium" | "high"
        #                  (numeric thinking_budget returns HTTP 400 on Gemini 3)
        #   Gemini 2.5  -> thinking_budget: int (0 disables thinking)
        # Set only ONE of these in config, matching the model generation in use.
        self.thinking_level  = config.get("thinking_level")   # e.g. "low", "medium", "high"
        self.disable_thinking = config.get("disable_thinking", False)
        self.thinking_budget  = config.get("thinking_budget")  # Gemini 2.5-era only

        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    @property
    def name(self) -> str:
        return self._name

    def _thinking_config(self):
        if self.thinking_level is not None:
            return types.ThinkingConfig(thinking_level=self.thinking_level)
        if self.disable_thinking:
            return types.ThinkingConfig(thinking_budget=0)
        if self.thinking_budget is not None:
            return types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return None

    def _generation_config(self):
        kwargs = {"max_output_tokens": self.max_tokens}
        tc = self._thinking_config()
        if tc is not None:
            kwargs["thinking_config"] = tc
        return types.GenerateContentConfig(**kwargs)

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self._name,
            contents=prompt,
            config=self._generation_config(),
        )
        return response.text.strip()

    def generate_structured(self, system: str, prompt: str, frames_b64: list[str] = None) -> str:
        parts = []
        if system:
            parts.append(types.Part.from_text(text=system + "\n\n"))
        if frames_b64:
            for b64 in frames_b64:
                parts.append(types.Part.from_bytes(
                    data=base64.b64decode(b64),
                    mime_type="image/jpeg",
                ))
        parts.append(types.Part.from_text(text=prompt))

        response = self.client.models.generate_content(
            model=self._name,
            contents=parts,
            config=self._generation_config(),
        )

        if response.text is None:
            fr = "unknown"
            try:
                if response.candidates:
                    fr = response.candidates[0].finish_reason
                elif response.prompt_feedback:
                    fr = f"prompt_blocked: {response.prompt_feedback.block_reason}"
            except (IndexError, AttributeError, TypeError):
                pass
            raise ValueError(f"Empty response (reason={fr})")

        return response.text.strip()