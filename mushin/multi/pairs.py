"""Pick out twin pairs whose first decisions only the pictures can settle, and score a model on
them with real, blank and swapped frames.

    python -m mushin.multi.pairs export --data DIR --out DIR [--pairs 100] [--skip 0]
    python -m mushin.multi.pairs score --checkpoint FILE --data DIR [--out FILE] [--batch 8]

A pair is scorable when both first decisions are there, the frames show the difference
(``faults.readable``), their text is identical and their right answers differ. The answer is the
object the chosen skill would handle, or "none" for abstaining. Identical text means a model that
ignores the frames answers both twins alike, so it can get at most half of them right: with blank
frames, 50% is what "the cameras decide" looks like.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from mushin.multi.scene import TEST_FAMILY
from mushin.schema import ABSTAIN

MODES = ("real", "blank", "swapped")
NONE = "none"
#: A point on nothing: never the right answer, even when stopping is.
MISSED = "elsewhere"
POINT_TOKENS = 1.5


def right_answer(record: dict[str, Any]) -> str:
    choice = record["labels"]["choice"]
    return NONE if choice == ABSTAIN else record["faults"]["truth"]["named_object"] or NONE


def shown_text(record: dict[str, Any]) -> str:
    return json.dumps([record["body"], record["task"], record["observation"], record["options"]],
                      sort_keys=True)


def scorable(records: Iterable[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    firsts: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        if record["step"] == 0:
            firsts[record["seed"]][record["faults"]["scene"]["twin"]] = record
    out = []
    for twins in firsts.values():
        if len(twins) != 2:
            continue
        a, b = twins[0], twins[1]
        clear = a["faults"].get("readable") and b["faults"].get("readable")
        if clear and shown_text(a) == shown_text(b) \
                and right_answer(a) != right_answer(b):
            out.append((a, b))
    return out


def export(data: Path, out: Path, pairs: int, skip: int = 0) -> int:
    """Write the first ``pairs`` scorable pairs (their first decisions only) as a dataset."""
    from mushin.data.splits import read_records

    found = scorable(read_records(data / "records.jsonl"))[skip: skip + pairs]
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for pair in found for r in pair))
    (out / "cards.json").write_text((data / "cards.json").read_text())
    (out / "images").mkdir(exist_ok=True)
    for pair in found:
        for record in pair:
            for path in filter(None, record["frames"].values()):
                if not (out / path).exists():
                    os.link(data / path, out / path)
    return len(found)


def frames_for(record: dict[str, Any], twin: dict[str, Any], data: Path, mode: str
               ) -> dict[str, Any]:
    from PIL import Image

    source = twin if mode == "swapped" else record
    out = {}
    for view, path in source["frames"].items():
        if path is None:
            continue
        with Image.open(data / path) as image:
            out[view] = Image.new("RGB", image.size) if mode == "blank" else image.convert("RGB")
    return out


def pointed_at(prediction: Any, record: dict[str, Any]) -> str:
    """The object nearest to the point, if the point is within about one token of it."""
    rows, columns = prediction.grid
    row, column = divmod(int(prediction.point[:-1].argmax()), columns)
    x, y = (column + 0.5) / columns, (row + 0.5) / rows
    away = {name: max(abs(u - x) * columns, abs(v - y) * rows)
            for name, (u, v) in record["faults"]["truth"]["uv"].items()}
    nearest = min(away, key=away.get)
    return nearest if away[nearest] <= POINT_TOKENS else MISSED


def answer(prediction: Any, cards: dict[str, Any], record: dict[str, Any]) -> str:
    best = int(prediction.choice.argmax())
    chosen = prediction.option_ids[best]
    if chosen == ABSTAIN:
        return NONE
    sha = next(o["card_sha256"] for o in record["options"] if o["option_id"] == chosen)
    schema = cards["skills"][sha]["input_schema"]["properties"]
    if prediction.point is not None and "object" in schema:
        return pointed_at(prediction, record)
    for at, name, logits in prediction.enums:
        if at == best and name == "object":
            return str(schema["object"]["enum"][int(logits.argmax())])
    return NONE


def summary(pairs: list[tuple[dict[str, Any], dict[str, Any]]],
            answers: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    out: dict[str, Any] = {"pairs": len(pairs), "decisions": 2 * len(pairs)}
    for mode, given in answers.items():
        hits = [[g == right_answer(r) for g, r in zip(gs, pair, strict=True)]
                for gs, pair in zip(given, pairs, strict=True)]
        by: dict[str, list[bool]] = defaultdict(list)
        for hit, (a, _) in zip(hits, pairs, strict=True):
            by[f"kind:{a['faults']['scene']['kind']}"] += hit
            by[f"body:{a['body']}"] += hit
            by["looks:" + ("held-out" if f"-{TEST_FAMILY}-" in a["seed"] else "trained")] += hit
        out[mode] = {
            "accuracy": round(sum(map(sum, hits)) / max(1, 2 * len(hits)), 4),
            "pair_accuracy": round(sum(map(all, hits)) / max(1, len(hits)), 4),
            "by": {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by.items())},
        }
    return out


def score(checkpoint: Path, data: Path, batch: int, device: str,
          modes: Iterable[str] = MODES) -> dict[str, Any]:
    import torch

    from mushin.data.splits import read_records
    from mushin.model.sequence import layout_from_tags, segments
    from mushin.train import checkpoint as saved
    from mushin.train.sft import autocast

    model = saved.load_for_inference(checkpoint, device)
    config = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
    results = config["data"].get("with_results", False)
    cards = json.loads((data / "cards.json").read_text())
    pairs = scorable(read_records(data / "records.jsonl"))
    rows = [(r, t) for a, b in pairs for r, t in ((a, b), (b, a))]
    answers: dict[str, list[tuple[str, str]]] = {}
    speed = time_per_decision(model, [r for r, _ in rows[:30]], cards, data, results, device)
    for mode in modes:
        given: list[str] = []
        for i in range(0, len(rows), batch):
            encoded = [model.backbone.encode(segments(
                r, cards, frames_for(r, t, data, mode), None, results,
                model.backbone.object_patches, model.backbone.pointing))
                for r, t in rows[i: i + batch]]
            with torch.no_grad(), autocast(device):
                predictions = model(model.backbone.collate(encoded),
                                    [layout_from_tags(e.tags) for e in encoded])
            given += [answer(p, cards, r)
                      for p, (r, _) in zip(predictions, rows[i: i + batch], strict=True)]
        answers[mode] = list(zip(given[::2], given[1::2], strict=True))
    return {**summary(pairs, answers), "ms_per_decision": speed}


def time_per_decision(model: Any, records: list[dict[str, Any]], cards: dict[str, Any],
                      data: Path, results: bool, device: str) -> dict[str, float]:
    """Median milliseconds for one decision on its own (reading the pictures and text included),
    with pictures as stored and at the size this checkpoint uses."""
    import statistics
    import time

    import torch

    from mushin.model.sequence import layout_from_tags, segments
    from mushin.train.sft import autocast

    used = getattr(model.backbone, "image_side", None)
    out = {}
    for name, side in (("stored", None), (str(used or "stored"), used)):
        model.backbone.image_side = side
        spent = []
        for record in records:
            frames = frames_for(record, record, data, "real")
            started = time.perf_counter()
            encoded = model.backbone.encode(segments(
                record, cards, frames, None, results, model.backbone.object_patches,
                model.backbone.pointing))
            with torch.no_grad(), autocast(device):
                prediction = model(model.backbone.collate([encoded]),
                                   [layout_from_tags(encoded.tags)])[0]
            float(prediction.choice.float().max())  # waits for the GPU
            spent.append(1000 * (time.perf_counter() - started))
        out[name] = round(statistics.median(spent[len(spent) // 6:]), 1)
    model.backbone.image_side = used
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.multi.pairs", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("export")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--skip", type=int, default=0)
    p = commands.add_parser("score")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default=None)
    options = parser.parse_args(argv)
    if options.command == "export":
        print(f"{export(options.data, options.out, options.pairs, options.skip)} pairs")
        return 0
    import torch

    device = options.device or ("cuda" if torch.cuda.is_available() else "cpu")
    result = score(options.checkpoint, options.data, options.batch, device)
    if options.out:
        options.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
