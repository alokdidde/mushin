"""Recompute the labels of a several-object dataset from its stored tries, without simulating.

    python -m mushin.multi.relabel DIR

Rewrites ``DIR/records.jsonl`` (from ``DIR/shards/`` when there are any, unpacking their frames)
with the current label rule (``build.LABEL_VERSION``); ``tries.jsonl`` keeps every try, so nothing
is lost. Also the step that turns a downloaded, sharded dataset into one that trains.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mushin.data.finalize import unpack_shards
from mushin.multi.build import LABEL_VERSION, _labels, pointless
from mushin.schema import validate_record


def relabel(record: dict[str, Any], tries: dict[str, Any], cards: dict[str, Any]
            ) -> dict[str, Any]:
    inputs = {o["skill_id"]: cards["skills"][o["card_sha256"]]["input_schema"]
              for o in record["options"] if o["kind"] == "skill"}
    truth = record["faults"]["truth"]
    labels = _labels(tries, record["teacher"]["option_id"], inputs, truth["named_object"],
                     pointless(truth))
    out = dict(record, labels=labels,
               provenance=dict(record["provenance"], label_version=LABEL_VERSION))
    validate_record(out)
    return out


def _rows(data: Path, name: str) -> list[dict[str, Any]]:
    paths = sorted(data.glob(f"shards/*/{name}")) or [data / name]
    return [json.loads(line) for path in paths for line in path.open()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.multi.relabel", description=__doc__)
    parser.add_argument("data", type=Path)
    options = parser.parse_args(argv)
    unpack_shards(options.data)
    cards = json.loads((options.data / "cards.json").read_text())
    tries = {t["record_id"]: t for t in _rows(options.data, "tries.jsonl")}
    records = _rows(options.data, "records.jsonl")
    fixed = [relabel(r, tries[r["record_id"]], cards) for r in records]
    changed = sum(a["labels"]["choice"] != b["labels"]["choice"]
                  for a, b in zip(records, fixed, strict=True))
    (options.data / "records.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in fixed))
    print(f"{len(fixed)} decisions, {changed} right answers changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
