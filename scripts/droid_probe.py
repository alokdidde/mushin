"""Is DROID success visible in the frames at all? A linear-probe check for the zero-shot test.

For the episodes and frame points in ``samples.jsonl`` it extracts the same scene and wrist
frames and fits cross-validated logistic regressions on (a) 16x16 colour thumbnails and
(b) Mushin's own vision features (the Qwen3.5 vision tower plus the trained connector,
mean-pooled). Folds are grouped by lab building so a probe cannot win by recognising the lab.

    python scripts/droid_probe.py runs/droid_zero_shot/samples.jsonl --droid droid_cache \
        --out runs/droid_zero_shot/probe.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch
from droid_zero_shot import CAMERAS, FPS, episodes_meta, fetch, frame_at, load_model, square
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def vision_features(model, image) -> np.ndarray:
    backbone = model.backbone
    out = backbone.image_processor(images=[image], return_tensors="pt")
    visual = backbone.model.visual
    dtype = next(visual.parameters()).dtype
    feats = backbone.model.get_image_features(out["pixel_values"].to(dtype),
                                              out["image_grid_thw"])
    feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats
    if isinstance(feats, (list, tuple)):
        feats = torch.cat(list(feats))
    return feats.float().mean(0).numpy()


def probe(x: np.ndarray, y: np.ndarray, groups: list[str], c: float) -> float:
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=c))
    p = cross_val_predict(model, x, y, cv=folds, groups=groups, method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    parser.add_argument("--droid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="alokdidde/mushin-0.8b-v0.1")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.samples.open()]
    meta = episodes_meta(args.droid).set_index("episode_index")
    model = load_model(args.model, "float32")
    containers: dict = {}

    def frame(cam: str, ep: int, index: int):
        key = f"videos/observation.images.{cam}"
        row = meta.loc[ep]
        chunk, f = int(row[f"{key}/chunk_index"]), int(row[f"{key}/file_index"])
        if (cam, chunk, f) not in containers:
            containers[(cam, chunk, f)] = av.open(str(fetch(
                f"{key}/chunk-{chunk:03d}/file-{f:03d}.mp4", args.droid)))
        start = float(row[f"{key}/from_timestamp"])
        return square(frame_at(containers[(cam, chunk, f)], start + index / FPS))

    result: dict = {}
    with torch.inference_mode():
        for point in ("start", "middle", "end"):
            rs = sorted((r for r in rows if r["point"] == point), key=lambda r: r["episode_index"])
            if not rs:
                continue
            thumbs, feats = [], []
            for r in rs:
                images = [frame(cam, r["episode_index"], r["frame_index"])
                          for cam in CAMERAS.values()]
                thumbs.append(np.concatenate([np.asarray(i.resize((16, 16))).ravel() / 255.0
                                              for i in images]))
                feats.append(np.concatenate([vision_features(model, i) for i in images]))
            y = np.array([r["success"] for r in rs], dtype=int)
            groups = [r["building"] for r in rs]
            result[point] = {
                "n": len(y),
                "thumbnail_16px_probe": probe(np.array(thumbs), y, groups, 0.01),
                "mushin_vision_feature_probe": probe(np.array(feats), y, groups, 0.01),
            }
            print(point, result[point], flush=True)
    result["note"] = ("5-fold logistic regression, folds grouped by lab building, so the score "
                      "is on labs the probe did not see.")
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
