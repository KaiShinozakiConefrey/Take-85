SYNTHESIS_PROMPT = """\
You are analyzing a short film to answer a question about it.

{inputs_block}

Question: {question}

Answer the question concisely (1-3 sentences) based only on the information provided above.
"""


def build_inputs_block(inputs: dict) -> str:
    parts = []
    if inputs.get("captions"):
        parts.append(f"[Visual Captions]\n{inputs['captions']}")
    if inputs.get("audio2t"):
        parts.append(f"[Audio Analysis]\n{inputs['audio2t']}")
    if inputs.get("subtitles"):
        parts.append(f"[Subtitles]\n{inputs['subtitles']}")
    return "\n\n".join(parts)


def synthesize_answer(question: str, inputs: dict, llm) -> str:
    inputs_block = build_inputs_block(inputs)
    prompt = SYNTHESIS_PROMPT.format(
        inputs_block=inputs_block,
        question=question,
    )
    frames_b64 = inputs.get("frames", [])
    if frames_b64 and hasattr(llm, "generate_structured"):
        return llm.generate_structured("", prompt, frames_b64=frames_b64)
    return llm.generate(prompt)