"""Decision records as model inputs and aligned targets."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from mushin.data.splits import load as load_splits
from mushin.data.splits import read_records
from mushin.model.backbone import Backbone, Encoded
from mushin.model.sequence import Layout, layout_from_tags, photo_segments, segments

IGNORE = -100


@dataclass
class Targets:
    soft: torch.Tensor  # [n_options]
    hard: int
    success: torch.Tensor  # [n_options], nan where unlabeled (abstain)
    numbers: list[int]  # bin per number slot, IGNORE if unlabeled
    enums: list[int]  # value index per enum slot, IGNORE if unlabeled
    #: Pointing: [scene tokens + 1], True where pointing is right (the last: nothing fits).
    point: torch.Tensor | None = None


@dataclass
class Example:
    record_id: str
    encoded: Encoded
    layout: Layout
    targets: Targets


def load_dataset(data: Path, splits: Sequence[str] | None = None,
                 limit: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cards = json.loads((data / "cards.json").read_text())
    owner = load_splits(data) if splits is not None else {}
    records = []
    for record in read_records(data / "records.jsonl"):
        if splits is not None and owner.get(record["episode_id"]) not in splits:
            continue
        records.append(record)
        if limit is not None and len(records) >= limit:
            break
    return records, cards


#: A pointed-at object must show at least this many pixels in the 384 px scene picture.
VISIBLE_PX = 30


def cells(boxes: Sequence[Sequence[float]], rows: int, columns: int) -> torch.Tensor:
    """Scene tokens whose centre is in one of the boxes (left, top, right, bottom as fractions),
    or the nearest token of a box too small to hold one."""
    y = (torch.arange(rows) + 0.5) / rows
    x = (torch.arange(columns) + 0.5) / columns
    out = torch.zeros(rows, columns, dtype=torch.bool)
    for left, top, right, bottom in boxes:
        inside = ((y >= top) & (y <= bottom))[:, None] & ((x >= left) & (x <= right))
        if not inside.any():
            row = min(rows - 1, max(0, int((top + bottom) / 2 * rows)))
            inside[row, min(columns - 1, max(0, int((left + right) / 2 * columns)))] = True
        out |= inside
    return out.flatten()


def point_target(record: dict[str, Any], grid: tuple[int, int]) -> torch.Tensor | None:
    """Where the named object is in the scene picture; None when that can't be judged (it is held,
    hidden or out of the picture)."""
    none = torch.zeros(1, dtype=torch.bool)
    if "photo" in record:
        found = cells(record["boxes"], *grid)
        return torch.cat([found, none if record["boxes"] else ~none])
    truth = record["faults"].get("truth") or {}
    if "named_object" not in truth or truth.get("held"):
        return None
    name = truth["named_object"]
    if name is None:
        return torch.cat([cells([], *grid), ~none])
    if ((truth.get("visible_px") or {}).get("scene") or {}).get(name, 0) < VISIBLE_PX:
        return None
    u, v = truth["uv"][name]
    return torch.cat([cells([(u - 0.06, v - 0.06, u + 0.06, v + 0.06)], *grid), none])


def targets_for(record: dict[str, Any], layout: Layout) -> Targets:
    labels = record["labels"]
    ids = layout.option_ids
    soft = torch.tensor([labels["choice_soft"][o] for o in ids], dtype=torch.float32)
    success = torch.tensor(
        [math.nan if labels["option_outcomes"][o]["success"] is None
         else float(labels["option_outcomes"][o]["success"]) for o in ids],
        dtype=torch.float32,
    )
    params = labels["params"]
    numbers = [params.get(ids[o], {}).get(name, {}).get("bin", IGNORE)
               for o, name, _ in layout.numbers]
    enums = [params.get(ids[o], {}).get(name, {}).get("index", IGNORE)
             for o, name, _ in layout.enums]
    point = point_target(record, layout.scene[1:]) if layout.scene else None
    return Targets(soft, ids.index(labels["choice"]), success, numbers, enums, point)


def make_example(record: dict[str, Any], cards: dict[str, Any], backbone: Backbone,
                 data: Path | None, rng: random.Random | None = None,
                 frames: bool = True, with_results: bool = False) -> Example:
    if "photo" in record:  # {"record_id", "photo": path, "goal", "boxes": [[l, t, r, b], ...]}
        photo = Image.open(data / record["photo"])
        encoded = backbone.encode(photo_segments(record["goal"], photo))
        layout, empty = layout_from_tags(encoded.tags), torch.zeros(0)
        return Example(record["record_id"], encoded, layout, Targets(
            empty, IGNORE, empty, [], [], point_target(record, layout.scene[1:])))
    images = None
    data = record.get("_dir", data)  # records mixed in from another dataset carry their folder
    if frames and data is not None:
        images = {v: Image.open(data / p) for v, p in record["frames"].items() if p is not None}
    encoded = backbone.encode(segments(
        record, cards, images, rng, with_results, backbone.object_patches, backbone.pointing,
        getattr(backbone, "short_text", False),
        wide=getattr(backbone, "wide_patches", False)))
    layout = layout_from_tags(encoded.tags)
    return Example(record["record_id"], encoded, layout, targets_for(record, layout))


def load_mixed(extra: Sequence[dict[str, Any]], records: list[dict[str, Any]],
               cards: dict[str, Any]) -> list[float]:
    """Append each ``extra`` dataset ({dir, splits, limit, share}) to ``records`` and its cards
    to ``cards``; return per-record sampling weights so that each extra dataset makes up
    ``share`` of the samples drawn and the base dataset the rest."""
    base = len(records)
    groups = []
    for spec in extra:
        folder = Path(spec["dir"])
        more, more_cards = load_dataset(folder, spec.get("splits"), spec.get("limit"))
        for name in ("tasks", "skills"):
            clash = set(cards[name]) & set(more_cards[name])
            if any(cards[name][k] != more_cards[name][k] for k in clash):
                raise ValueError(f"{folder}: cards.json {name} disagree with the base dataset")
            cards[name].update(more_cards[name])
        for record in more:
            record["_dir"] = folder
        groups.append((len(more), float(spec["share"])))
        records += more
    rest = 1.0 - sum(share for _, share in groups)
    if rest <= 0:
        raise ValueError("data.extra shares must add up to less than 1")
    weights = [rest / base] * base
    for count, share in groups:
        weights += [share / count] * count
    return weights


class DecisionDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict[str, Any]], cards: dict[str, Any], backbone: Backbone,
                 data: Path | None, shuffle_options: bool, frames: bool = True,
                 seed: int = 0, with_results: bool = False, result_dropout: float = 0.0
                 ) -> None:
        self.records, self.cards, self.backbone = records, cards, backbone
        self.data, self.shuffle, self.frames = data, shuffle_options, frames
        self.with_results = with_results  # show earlier steps' tool results
        #: Share of training examples shown without those results (the steps stay), so the
        #: model checks the picture (is the drawer really open?) instead of trusting them.
        self.result_dropout = result_dropout
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Example:
        rng = random.Random(self.rng.random()) if self.shuffle else None
        results = self.with_results
        drop = self.result_dropout
        if results and rng is not None and drop and rng.random() < drop:
            results = False
        return make_example(self.records[index], self.cards, self.backbone, self.data, rng,
                            self.frames, results)


def collate(backbone: Backbone):
    def run(examples: list[Example]) -> tuple[dict[str, Any], list[Example]]:
        return backbone.collate([e.encoded for e in examples]), examples

    return run
