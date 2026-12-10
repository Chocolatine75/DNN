import json
from pathlib import Path

import cv2
import numpy as np


def sharpness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = 480 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {path}")
    return frames, fps


def select_sharpest(scores, num_frames):
    n = len(scores)
    num_frames = min(num_frames, n)
    bounds = np.linspace(0, n, num_frames + 1).astype(int)
    return [int(a + np.argmax(scores[a:b])) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def resize_max(frame, max_side):
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def extract_frames(video, out_dir, num_frames=150, max_side=1600):
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    frames, fps = read_video(video)
    scores = np.array([sharpness(f) for f in frames])
    keep = select_sharpest(scores, num_frames)
    names = []
    for rank, idx in enumerate(keep):
        name = f"frame_{rank:05d}.jpg"
        cv2.imwrite(str(images_dir / name), resize_max(frames[idx], max_side), [cv2.IMWRITE_JPEG_QUALITY, 95])
        names.append(name)
    uniform = np.linspace(0, len(frames) - 1, len(keep)).astype(int)
    stats = {
        "video": str(video),
        "fps": fps,
        "num_video_frames": len(frames),
        "num_selected": len(keep),
        "source_indices": keep,
        "resolution": list(frames[0].shape[:2][::-1]),
        "sharpness_selected_median": float(np.median(scores[keep])),
        "sharpness_uniform_median": float(np.median(scores[uniform])),
        "sharpness_all_median": float(np.median(scores)),
    }
    (out_dir / "frames.json").write_text(json.dumps(stats, indent=2))
    return stats
