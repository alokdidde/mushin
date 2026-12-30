"""Score a Mushin checkpoint on the real-footage questions of labs it never saw.

    python -m mushin.real.score --checkpoint FILE --data data/real [--out FILE] [--limit N]

Every test record is scored three times: with its own camera frames, with blank frames, and with
the frames of another test sample of the same question whose right answer differs ("swapped").
The text is the same in all three, so any change comes from the pictures alone.

Reports, per mode: accuracy per question, and for the outcome question the AUROC of
P(succeeded) = p(succeeded) / (p(succeeded) + p(failed)), overall and per lab (labs come from
``analysis.jsonl``, which never reaches the model).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

MODES = ("real", "blank", "swapped")


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return None
    ranked = sorted(scores)
    # average ranks (ties share rank)
    rank: dict[float, float] = {}
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1] == ranked[i]:
            j += 1
        rank[ranked[i]] = (i + j) / 2 + 1
        i = j + 1
    total = sum(rank[s] for s in pos)
    return (total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def test_rows(data: Path, limit: int | None, seed: int = 0) -> list[dict[str, Any]]:
    from mushin.data.splits import load, read_records

    owner = load(data)
    info = {json.loads(line)["episode_id"]: json.loads(line)
            for line in (data / "analysis.jsonl").open()}
    rows = [{"record": r, **info[r["episode_id"]]} for r in read_records(data / "records.jsonl")
            if owner.get(r["episode_id"]) == "test"]
    rng = random.Random(seed)
    if limit:
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_q[row["question"]].append(row)
        rows = [r for q in sorted(by_q) for r in rng.sample(by_q[q], min(limit, len(by_q[q])))]
    # A swap partner: same question, different right answer, another DROID episode.
    pool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pool[(row["question"], row["answer"])].append(row)
    for row in rows:
        others = [r for (q, a), rs in pool.items() if q == row["question"] and a != row["answer"]
                  for r in rs if r["droid_episode"] != row["droid_episode"]]
        if not others:  # only one answer among the test samples of this question
            others = [r for r in rows if r["question"] == row["question"]
                      and r["droid_episode"] != row["droid_episode"]] or [row]
        row["partner"] = rng.choice(others)["record"]
    return rows


def frames(record: dict[str, Any], partner: dict[str, Any], data: Path, mode: str
           ) -> dict[str, Any]:
    from PIL import Image

    source = partner if mode == "swapped" else record
    out = {}
    for view, path in source["frames"].items():
        with Image.open(data / path) as image:
            out[view] = Image.new("RGB", image.size) if mode == "blank" else image.convert("RGB")
    return out


def summarise(rows: list[dict[str, Any]], probs: dict[str, list[dict[str, float]]]
              ) -> dict[str, Any]:
    out: dict[str, Any] = {"records": len(rows),
                           "labs": sorted({r["lab"] for r in rows}).__len__()}
    for mode, given in probs.items():
        acc: dict[str, list[bool]] = defaultdict(list)
        scores, labels = [], []
        lab_scores: dict[str, tuple[list[float], list[bool]]] = defaultdict(lambda: ([], []))
        for row, p in zip(rows, given, strict=True):
            q = row["question"]
            answers = {k.split("-", 2)[2].rsplit("@", 1)[0]: v for k, v in p.items()
                       if k.startswith(f"answer-{q}-")}
            acc[q].append(max(answers, key=answers.get) == row["answer"])
            if q == "outcome":
                s = answers["succeeded"] / max(1e-12, answers["succeeded"] + answers["failed"])
                scores.append(s)
                labels.append(row["answer"] == "succeeded")
                lab_scores[row["lab"]][0].append(s)
                lab_scores[row["lab"]][1].append(row["answer"] == "succeeded")
        per_lab = {}
        for i, (s, y) in enumerate(sorted(lab_scores.values(), key=lambda v: -len(v[0]))):
            value = auroc(s, y)
            per_lab[f"lab{i + 1}"] = [None if value is None else round(value, 3), len(s)]
        out[mode] = {
            "accuracy": {q: [round(sum(v) / len(v), 4), len(v)] for q, v in sorted(acc.items())},
            "outcome_auroc": None if not scores else round(auroc(scores, labels), 4),
            "outcome_auroc_by_lab": per_lab,
        }
    return out


def score(checkpoint: Path, data: Path, batch: int, device: str, limit: int | None,
          modes: tuple[str, ...] = MODES) -> dict[str, Any]:
    import torch

    from mushin.model.sequence import layout_from_tags, segments
    from mushin.train import checkpoint as saved
    from mushin.train.sft import autocast

    model = saved.load_for_inference(checkpoint, device)
    config = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
    results = config["data"].get("with_results", False)
    cards = json.loads((data / "cards.json").read_text())
    rows = test_rows(data, limit)
    probs: dict[str, list[dict[str, float]]] = {}
    for mode in modes:
        out: list[dict[str, float]] = []
        for i in range(0, len(rows), batch):
            chunk = rows[i: i + batch]
            encoded = [model.backbone.encode(segments(
                r["record"], cards, frames(r["record"], r["partner"], data, mode), None, results,
                model.backbone.object_patches))
                for r in chunk]
            with torch.no_grad(), autocast(device):
                predictions = model(model.backbone.collate(encoded),
                                    [layout_from_tags(e.tags) for e in encoded])
            for p in predictions:
                pr = torch.softmax(p.choice.float(), -1).tolist()
                out.append(dict(zip(p.option_ids, pr, strict=True)))
        probs[mode] = out
    result = summarise(rows, probs)
    result["checkpoint"] = str(checkpoint)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.real.score", description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="test records per question")
    parser.add_argument("--device", default=None)
    a = parser.parse_args(argv)
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    result = score(a.checkpoint, a.data, a.batch, device, a.limit)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
