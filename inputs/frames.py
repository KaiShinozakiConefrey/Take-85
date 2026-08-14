from __future__ import annotations

import base64
import os
from pathlib import Path

def load_frames(video_id: str, frames_dir: str, n_frames: int = 20) -> list[str]:
    """
    Load precomputed keyframes from frames_dir/<video_id>/*.jpg
    Returns a list of base64-encoded JPEG strings.
    """
    video_dir = Path(frames_dir) / video_id
    if not video_dir.exists():
        return []

    frame_paths = sorted(video_dir.glob("*.jpg"))
    if not frame_paths:
        return []

    # Subsample to n_frames if more exist
    if len(frame_paths) > n_frames:
        import numpy as np
        indices = np.linspace(0, len(frame_paths) - 1, n_frames, dtype=int)
        frame_paths = [frame_paths[i] for i in indices]

    frames_b64 = []
    for path in frame_paths:
        with open(path, "rb") as f:
            frames_b64.append(base64.b64encode(f.read()).decode("utf-8"))

    return frames_b64