import json
import os
import pandas as pd

_af3_cache = {}
_sfx_cache = {}


def _load_af3(audio_path: str) -> dict:
    if audio_path not in _af3_cache:
        with open(audio_path) as f:
            records = json.load(f)
        _af3_cache[audio_path] = {r["video_id"]: r for r in records}
    return _af3_cache[audio_path]


def _load_sfx(sfx_path: str) -> dict:
    if sfx_path not in _sfx_cache:
        with open(sfx_path) as f:
            records = json.load(f)
        _sfx_cache[sfx_path] = {r["video_id"]: r for r in records}
    return _sfx_cache[sfx_path]


def load_audio2t(video_id: str, audio_path: str, sfx_path: str = None) -> str:
    """
    AudioFlamingo3 analysis: music/sound descriptions + scores, plus SFX analysis.
    Subtitles are a separate channel — see load_subtitles.
    """
    parts = []

    # Music AF3 chunks
    if audio_path and os.path.exists(audio_path):
        af3_lookup = _load_af3(audio_path)
        record = af3_lookup.get(video_id, {})
        for c in record.get("chunks", []):
            lines = [f"[{c['chunk']}]"]
            if c.get("description"):
                lines.append(f"Description: {c['description']}")
            if c.get("scores"):
                lines.append(f"Mood/Affect: {c['scores']}")
            parts.append("\n".join(lines))

    # SFX analysis
    if sfx_path and os.path.exists(sfx_path):
        sfx_lookup = _load_sfx(sfx_path)
        record = sfx_lookup.get(video_id, {})
        sfx_desc = record.get("sfx_description", "")
        if sfx_desc:
            parts.append(f"[Sound Effects]\n{sfx_desc}")

    return "\n\n".join(parts)


def load_subtitles(video_id: str, subtitles_path: str) -> str:
    """Whisper subtitles ONLY, timestamped and quality-filtered."""
    if not (subtitles_path and os.path.exists(subtitles_path)):
        return ""
    df = pd.read_parquet(subtitles_path)
    rows = df[
        (df["video_id"] == video_id) &
        (df["no_speech_prob"] < 0.5) &
        (df["avg_logprob"] > -1.0)
    ].sort_values("start")
    lines = []
    for _, r in rows.iterrows():
        if pd.notna(r["text"]):
            t = int(r["start"])
            lines.append(f"[{t//60:02d}:{t%60:02d}] {r['text'].strip()}")
    return "\n".join(lines)