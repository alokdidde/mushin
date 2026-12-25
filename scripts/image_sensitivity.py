"""How much do Mushin's outputs depend on the camera frames? Runs sim decision records three
ways: with their own frames, with frames from another record, and with no frames, and reports
how much P(success) and P(choice) move and the success-head AUROC of each.

    python scripts/image_sensitivity.py DATA_DIR --out image_sensitivity.json --n 60
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from droid_zero_shot import load_model  # noqa: E402  (same folder)
from PIL import Image
from sklearn.metrics import roc_auc_score

from mushin.model.sequence import layout_from_tags, segments


def run(model, record, cards, images):
    encoded = model.backbone.encode(segments(record, cards, images))
    layout = layout_from_tags(encoded.tags)
    pred = model(model.backbone.collate([encoded]), [layout])[0]
    choice = torch.softmax(pred.choice.float(), -1).tolist()
    success = torch.sigmoid(pred.success.float()).tolist()
    return dict(zip(layout.option_ids, choice, strict=True)), dict(
        zip(layout.option_ids, success, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="folder with records.jsonl, cards.json, images/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--model", default="alokdidde/mushin-0.8b-v0.1")
    args = parser.parse_args()
    cards = json.loads((args.data / "cards.json").read_text())
    records = [json.loads(line) for line in (args.data / "records.jsonl").open()]
    records = [r for r in records if r.get("frames") and all(r["frames"].values())]
    rng = random.Random(0)
    picked = rng.sample(records, min(args.n, len(records)))
    model = load_model(args.model, "float32")

    def frames(r):
        return {k: Image.open(args.data / v).convert("RGB") for k, v in r["frames"].items()}

    rows = []
    with torch.inference_mode():
        for r in picked:
            other = rng.choice([o for o in records if o["episode_id"] != r["episode_id"]])
            out = {}
            for name, images in (("own", frames(r)), ("swapped", frames(other)), ("none", None)):
                out[name] = run(model, r, cards, images)
            labels = {o: v["success"] for o, v in r["labels"]["option_outcomes"].items()
                      if v.get("success") is not None}
            rows.append({"record_id": r["record_id"], "labels": labels, **out})

    summary: dict = {"records": len(rows)}
    for variant in ("swapped", "none"):
        ds = [abs(row[variant][1][o] - row["own"][1][o]) for row in rows for o in row["labels"]]
        dc = [abs(row[variant][0][o] - row["own"][0][o]) for row in rows for o in row["own"][0]]
        summary[f"mean_abs_change_p_success_{variant}"] = round(float(np.mean(ds)), 4)
        summary[f"mean_abs_change_p_choice_{variant}"] = round(float(np.mean(dc)), 4)
    for variant in ("own", "swapped", "none"):
        y = [int(row["labels"][o]) for row in rows for o in row["labels"]]
        s = [row[variant][1][o] for row in rows for o in row["labels"]]
        if len(set(y)) == 2:
            summary[f"success_auroc_{variant}"] = round(float(roc_auc_score(y, s)), 3)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
