from __future__ import annotations

import os
import anthropic

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class ClaudeLLM:
    def __init__(self, config: dict):
        self.config = config
        self._name = config.get("model_name", "claude-sonnet-4-6")
        self.max_tokens = config.get("max_tokens", 1024)
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    @property
    def name(self) -> str:
        return self._name

    def generate(self, prompt: str) -> str:
        message = self.client.messages.create(
            model=self._name,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text.strip()

    def generate_structured(self, system: str, prompt: str, frames_b64: list[str] = None) -> str:
        """
        Call Claude with optional base64 frame images.
        frames_b64: list of base64-encoded JPEG strings.
        """
        content = []

        # Interleave frames before the text prompt
        if frames_b64:
            for b64 in frames_b64:
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64,
                    }
                })

        content.append({"type": "text", "text": prompt})

        message = self.client.messages.create(
            model=self._name,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )
        return message.content[0].text.strip()