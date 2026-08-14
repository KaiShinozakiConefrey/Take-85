"""
LLM registry with lazy imports — each wrapper's SDK is only imported when that
LLM type is actually loaded. This means a machine running only Mistral+vLLM
doesn't need google-genai or anthropic installed.
"""
import importlib

# type -> (module, class name)
LLM_REGISTRY = {
    "mistral":      ("llms.mistral",      "MistralLLM"),
    "mistral_vllm": ("llms.mistral_vllm", "MistralVLLM"),
    "qwen":         ("llms.qwen",         "QwenLLM"),
    "claude":       ("llms.claude",       "ClaudeLLM"),
    "gemini":       ("llms.gemini",       "GeminiLLM"),
}


def load_llm(config: dict):
    key = config["type"]
    if key not in LLM_REGISTRY:
        raise ValueError(f"Unknown LLM type '{key}'. Available: {list(LLM_REGISTRY)}")
    module_path, class_name = LLM_REGISTRY[key]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)(config)