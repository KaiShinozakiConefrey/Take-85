import pandas as pd

def load_captions(video_id: str, captions_path: str) -> str:
    df = pd.read_parquet(captions_path)
    rows = df[df["video_id"] == video_id].sort_values("shot_nb")
    lines = []
    for _, r in rows.iterrows():
        if pd.notna(r["captions"]):
            lines.append(f"[Shot {int(r.shot_nb)}] {r.captions.strip()}")
    return "\n".join(lines)