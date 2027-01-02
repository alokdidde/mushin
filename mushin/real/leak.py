"""Checks, before any training, that the real-footage questions can only be answered from the
camera images.

    python -m mushin.real.leak --data data/real --out runs/real_leak [--decode 6] [--reach 6]

1. Decoded inputs: a few records turned into the exact token sequence the model receives
   (tokenizer decode, image placeholders collapsed) and the camera images rebuilt from the
   pixel tensor the vision tower receives. Saved as ``decoded/*.txt`` and ``decoded/*.png``.
2. Same text: for each question, how many different texts the records have (must be 1), and
   whether any lab, operator, episode number or file name appears in them.
3. Text-only model: TF-IDF + logistic regression on the text, trained on the training labs and
   scored on the unseen labs. Must be at chance.
4. Simple image model: logistic regression on 16x16 thumbnails of both cameras, same split.
   Not a leak test; a floor the trained model has to beat, and a warning sign if it is very high.
5. Pictures reach the model: the base backbone's hidden state at the ``Decide:`` token for the
   same text with real, blank and swapped frames. Real and swapped must differ from each other.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mushin.model.sequence import segments

BACKBONE = {"kind": "vlm", "name": "Qwen/Qwen3.5-0.8B", "dtype": "float32"}


def load(data: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    from mushin.data.splits import read_records

    cards = json.loads((data / "cards.json").read_text())
    info = {}
    for line in (data / "analysis.jsonl").open():
        row = json.loads(line)
        info[row["episode_id"]] = row
    return list(read_records(data / "records.jsonl")), cards, info


def text_of(record: dict[str, Any], cards: dict[str, Any]) -> str:
    """The text segments the model reads, in order, with images marked."""
    parts = []
    for s in segments(record, cards, {"scene": True, "wrist": True}):
        parts.append("<image>" if s.kind == "image" else s.value)
    return "".join(parts)


def rebuild_image(pixel_values: Any, grid: Any, processor: Any) -> Any:
    """Invert Qwen2-VL patching: the picture the vision tower is given, as a PIL image."""
    import numpy as np
    from PIL import Image

    t, h, w = (int(x) for x in grid)
    m = processor.merge_size
    ps, tps = processor.patch_size, processor.temporal_patch_size
    x = pixel_values.float().numpy().reshape(t, h // m, w // m, m, m, 3, tps, ps, ps)
    x = x.transpose(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t * tps, 3, h * ps, w * ps)[0]
    mean = np.array(processor.image_mean).reshape(3, 1, 1)
    std = np.array(processor.image_std).reshape(3, 1, 1)
    x = np.clip((x * std + mean) * 255, 0, 255).astype("uint8").transpose(1, 2, 0)
    return Image.fromarray(x)


def decode(records: list[dict[str, Any]], cards: dict[str, Any], data: Path, out: Path,
           n: int, backbone: Any) -> list[dict[str, Any]]:
    from PIL import Image

    folder = out / "decoded"
    folder.mkdir(parents=True, exist_ok=True)
    picked, seen = [], Counter()
    for r in records:
        q = r["faults"]["question"]
        if seen[q] < max(1, n // 3):
            picked.append(r)
            seen[q] += 1
    shown = []
    for i, r in enumerate(picked):
        images = {v: Image.open(data / p).convert("RGB") for v, p in r["frames"].items()}
        encoded = backbone.encode(segments(r, cards, images))
        text = backbone.tokenizer.decode(encoded.input_ids)
        pad = backbone.tokenizer.decode([backbone.image_token_id])
        text = re.sub(f"(?:{re.escape(pad)})+",
                      lambda m, pad=pad: f"[{len(m.group(0)) // len(pad)} image tokens]", text)
        (folder / f"{i}.txt").write_text(text)
        for (pixels, grid), view in zip(encoded.images, images, strict=True):
            rebuild_image(pixels, grid, backbone.image_processor).save(folder / f"{i}-{view}.png")
        shown.append({"index": i, "question": r["faults"]["question"],
                      "right_answer": r["labels"]["choice"], "tokens": len(encoded.input_ids),
                      "image_tokens": sum(encoded.image_mask), "text": text})
    return shown


def same_text(records: list[dict[str, Any]], cards: dict[str, Any],
              info: dict[str, dict[str, Any]], data: Path) -> dict[str, Any]:
    texts: dict[str, set[str]] = defaultdict(set)
    for r in records:
        texts[r["faults"]["question"]].add(text_of(r, cards))
    secrets: set[str] = set()
    index = data / "index.parquet"
    if index.exists():  # the real lab and operator names (records only hold hashes of them)
        import pandas as pd

        meta = pd.read_parquet(index, columns=["lab", "operator"])
        secrets |= {str(x) for x in meta["lab"].dropna().unique()}
        secrets |= {str(x) for x in meta["operator"].dropna().unique()}
    for row in info.values():
        secrets |= {str(row["lab"]), str(row["operator"])}
    found, numbers = [], set()
    for ts in texts.values():
        for t in ts:
            found += [x for x in secrets if len(x) > 2 and x in t]
            numbers |= set(re.findall(r"\d+", t))
            if re.search(r"\.(jpg|png|mp4)|images/|droid|episode", t, re.I):
                found.append("file name or dataset name")
    return {"distinct_texts_per_question": {q: len(ts) for q, ts in sorted(texts.items())},
            "metadata_found_in_text": sorted(set(found)),
            "numbers_in_text": sorted(numbers, key=int)}


def text_only(records: list[dict[str, Any]], cards: dict[str, Any],
              owner: dict[str, str], info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    out = {}
    for q in sorted({r["faults"]["question"] for r in records}):
        rs = [r for r in records if r["faults"]["question"] == q]
        train = [r for r in rs if owner[r["episode_id"]] == "train"]
        test = [r for r in rs if owner[r["episode_id"]] == "test"]
        vec = TfidfVectorizer(ngram_range=(1, 2)).fit([text_of(r, cards) for r in train])
        y_train = [r["labels"]["choice"] for r in train]
        y_test = [r["labels"]["choice"] for r in test]
        majority = Counter(y_train).most_common(1)[0][0]
        if len(set(y_train)) < 2:
            out[q] = {"note": "one class"}
            continue
        model = LogisticRegression(max_iter=1000).fit(
            vec.transform([text_of(r, cards) for r in train]), y_train)
        pred = model.predict(vec.transform([text_of(r, cards) for r in test]))
        out[q] = {"text_only_accuracy": round(sum(p == y for p, y in zip(pred, y_test,
                                                                         strict=True))
                                              / len(test), 4),
                  "always_most_common_accuracy": round(sum(y == majority for y in y_test)
                                                       / len(test), 4),
                  "test": len(test)}
        if q == "outcome":
            from sklearn.metrics import roc_auc_score

            proba = model.predict_proba(vec.transform([text_of(r, cards) for r in test]))
            col = list(model.classes_).index(next(c for c in model.classes_ if "succeeded" in c))
            out[q]["text_only_auroc"] = round(roc_auc_score(
                [("succeeded" in y) for y in y_test], proba[:, col]), 4)
    return out


def thumbnails(records: list[dict[str, Any]], data: Path, owner: dict[str, str]
               ) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def feats(r):
        return np.concatenate([np.asarray(Image.open(data / r["frames"][v]).convert("RGB")
                                          .resize((16, 16)), dtype="float32").ravel() / 255
                               for v in ("scene", "wrist")])

    out = {}
    for q in sorted({r["faults"]["question"] for r in records}):
        rs = [r for r in records if r["faults"]["question"] == q]
        train = [r for r in rs if owner[r["episode_id"]] == "train"]
        test = [r for r in rs if owner[r["episode_id"]] == "test"]
        x_train = np.stack([feats(r) for r in train])
        x_test = np.stack([feats(r) for r in test])
        y_train = [r["labels"]["choice"] for r in train]
        y_test = [r["labels"]["choice"] for r in test]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05))
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        out[q] = {"thumbnail_accuracy": round(float(np.mean(pred == np.array(y_test))), 4),
                  "test": len(test)}
        if q == "outcome":
            col = [i for i, c in enumerate(model.classes_) if "succeeded" in c][0]
            out[q]["thumbnail_auroc"] = round(roc_auc_score(
                ["succeeded" in y for y in y_test], model.predict_proba(x_test)[:, col]), 4)
    return out


def reach(records: list[dict[str, Any]], cards: dict[str, Any], data: Path, n: int,
          backbone: Any) -> dict[str, Any]:
    import torch
    from PIL import Image

    from mushin.model.sequence import layout_from_tags

    def hidden(record, images):
        encoded = backbone.encode(segments(record, cards, images))
        with torch.no_grad():
            h = backbone(backbone.collate([encoded]))[0]
        return h[layout_from_tags(encoded.tags).decide].float()

    rs = records[: n + 1]
    rows = []
    for r, other in zip(rs, rs[1:], strict=False):
        real = {v: Image.open(data / p).convert("RGB") for v, p in r["frames"].items()}
        swapped = {v: Image.open(data / p).convert("RGB") for v, p in other["frames"].items()}
        blank = {v: Image.new("RGB", im.size) for v, im in real.items()}
        h_real, h_swap, h_blank = hidden(r, real), hidden(r, swapped), hidden(r, blank)
        h_again = hidden(r, real)
        cos = torch.nn.functional.cosine_similarity
        rows.append({"real_vs_same_again": round(float(1 - cos(h_real, h_again, dim=0)), 6),
                     "real_vs_swapped": round(float(1 - cos(h_real, h_swap, dim=0)), 6),
                     "real_vs_blank": round(float(1 - cos(h_real, h_blank, dim=0)), 6)})
    return {"cosine_distance_at_decide": rows,
            "note": "0 = identical hidden state; the text is the same in all three"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.real.leak", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decode", type=int, default=6)
    parser.add_argument("--reach", type=int, default=6)
    parser.add_argument("--no-backbone", action="store_true")
    a = parser.parse_args(argv)
    from mushin.data.splits import load as load_splits

    records, cards, info = load(a.data)
    owner = load_splits(a.data)
    a.out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"records": len(records),
                              "by_split": Counter(owner[r["episode_id"]] for r in records)}
    result["same_text"] = same_text(records, cards, info, a.data)
    result["text_only"] = text_only(records, cards, owner, info)
    result["thumbnails"] = thumbnails(records, a.data, owner)
    print(json.dumps(result, indent=1), flush=True)
    if not a.no_backbone:
        from mushin.model.backbone import build_backbone

        backbone = build_backbone(dict(BACKBONE)).eval()
        result["decoded"] = decode(records, cards, a.data, a.out, a.decode, backbone)
        result["reach"] = reach(records, cards, a.data, a.reach, backbone)
    (a.out / "leak.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "decoded"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
