import os
from .captions import load_captions
from .audio2t  import load_audio2t, load_subtitles
from .frames   import load_frames


class MissingInputError(Exception):
    """Raised when a requested input source is missing or empty."""
    pass


def validate_input_files(input_config: dict):
    """
    Startup check: for every enabled modality, confirm its source file/dir exists.
    Raises MissingInputError listing everything missing. Call once before a run.
    """
    missing = []

    if input_config.get("captions"):
        p = input_config.get("captions_path")
        if not p or not os.path.exists(p):
            missing.append(f"captions_path: {p}")

    if input_config.get("audio2t"):
        p = input_config.get("audio_path")
        if not p or not os.path.exists(p):
            missing.append(f"audio_path: {p}")
        sfx = input_config.get("sfx_path")
        if sfx and not os.path.exists(sfx):
            missing.append(f"sfx_path: {sfx}")

    if input_config.get("subtitles"):
        p = input_config.get("subtitles_path")
        if not p or not os.path.exists(p):
            missing.append(f"subtitles_path: {p}")

    if input_config.get("frames"):
        p = input_config.get("frames_dir")
        if not p or not os.path.isdir(p):
            missing.append(f"frames_dir: {p}")

    if missing:
        raise MissingInputError(
            "Requested input sources are missing:\n  " + "\n  ".join(missing)
        )


def load_inputs(video_id: str, input_config: dict, strict: bool = True) -> dict:
    """
    Load all enabled modalities for a video.
    If strict=True, raises MissingInputError when an enabled modality returns
    empty for this video (so a film missing from an otherwise-valid file is
    caught rather than silently degrading the input).
    """
    result = {}
    empty  = []

    if input_config.get("captions"):
        val = load_captions(video_id, input_config["captions_path"])
        result["captions"] = val
        if not val.strip():
            empty.append("captions")

    if input_config.get("audio2t"):
        val = load_audio2t(video_id, input_config["audio_path"], input_config.get("sfx_path"))
        result["audio2t"] = val
        if not val.strip():
            empty.append("audio2t")

    if input_config.get("subtitles"):
        val = load_subtitles(video_id, input_config["subtitles_path"])
        result["subtitles"] = val
        if not val.strip():
            empty.append("subtitles")

    if input_config.get("frames"):
        val = load_frames(
            video_id=video_id,
            frames_dir=input_config["frames_dir"],
            n_frames=input_config.get("n_frames", 20),
        )
        result["frames"] = val
        if not val:
            empty.append("frames")

    if strict and empty:
        raise MissingInputError(
            f"video {video_id}: requested input(s) returned empty: {', '.join(empty)}"
        )

    return result