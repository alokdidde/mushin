"""Score a step planner on whole short goals, per challenge, and on saved decision moments.

    python -m mushin.steps.evaluate run --deciders teacher,blind,retry [--checkpoint CKPT]
        [--per-cell 20] [--variants familiar,new_colors,new_look,unseen_body] --out FILE
    python -m mushin.steps.evaluate moments --checkpoint CKPT --data DIR --out FILE
        [--knockouts real,blank,noise,swapped,no_history,no_readings]

``run`` plays every test scene (family ``stepstest``, never in training) to the end with each
decider. A goal counts as handled when the planner's final report is the right one (done only
if the drawer really is open or shut, stuck for a jammed drawer, unreachable, no_match or
ambiguous), no other drawer moved, and it took at most 14 decisions. Scores are given per kind
of trouble, per variant (familiar, new colours, new look, unseen body), per goal and per kind of
wording, with the share of wrong stops (gave up or said done too early) and of over-tries (ran
out of decisions), steps per goal and time per decision.

Deciders: ``teacher`` (knows which handle is meant: the ceiling), ``blind`` (a fixed recipe on
the first handle listed, no pictures, no retries), ``retry`` (rules with a perfect object finder
that retry but never stop early), ``mushin`` (a checkpoint, with ``--knockout`` for blank, noisy
or swapped pictures, no history or no readings).

``moments`` scores single decisions of a built test set against their labels: the step, the
handle, and the report, overall and after a failed step, under the knock-outs.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from mushin.steps import build as B
from mushin.steps import policy as P
from mushin.steps import scene as S

KNOCKOUTS = ("real", "blank", "noise", "swapped", "no_history", "no_readings")


# ------------------------------------------------------------------------------ deciders
class Teacher:
    name = "teacher"

    def decide(self, world: S.StepWorld, view: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return P.teacher(view, world.history, world.key["meant"], world.key["ambiguous"],
                         world.scene.goal)


class Blind:
    name = "blind"

    def decide(self, world: S.StepWorld, view: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return P.blind_recipe(view, world.history, world.scene.goal, random.Random(0))


class Retry:
    name = "retry"

    def decide(self, world: S.StepWorld, view: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return P.retry_rules(view, world.history, world.key["meant"], world.scene.goal)


def _blank(image: Any) -> Any:
    from PIL import Image

    return Image.new("RGB", image.size, (0, 0, 0))


def _noise(image: Any, rng: random.Random) -> Any:
    import numpy as np
    from PIL import Image

    pixels = np.asarray(image).astype("float32")
    noisy = pixels + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 60, pixels.shape)
    return Image.fromarray(np.clip(noisy, 0, 255).astype("uint8"))


def knock(record: dict[str, Any], images: dict[str, Any], mode: str, rng: random.Random,
          other: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The record and pictures as a knock-out shows them."""
    if mode == "blank":
        images = {k: _blank(v) for k, v in images.items()}
    elif mode == "noise":
        images = {k: _noise(v, rng) for k, v in images.items()}
    elif mode == "swapped" and other is not None:
        images = other
    elif mode == "no_history":
        record = {**record, "history": []}
    elif mode == "no_readings":
        record = {**record, "history": [
            {**h, "tool_results": [{k: v for k, v in r.items()
                                    if k not in ("holding", "blocked", "force")}
                                   for r in h["tool_results"]]} for h in record["history"]]}
    return record, images


class Mushin:
    """A checkpoint in Mushin's seat. Steps take the most likely handle and the expected
    distance; a report takes the most likely outcome; abstain counts as a report of stuck."""

    def __init__(self, checkpoint: Path, device: str = "cpu", knockout: str = "real") -> None:
        import torch

        from mushin.train import checkpoint as saved

        self.model = saved.load_for_inference(checkpoint, device)
        config = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
        self.results = bool(config["data"].get("with_results", False))
        self.device, self.knockout = device, knockout
        self.name = "mushin" if knockout == "real" else f"mushin:{knockout}"
        self.rng = random.Random(0)
        self.last_images: dict[str, Any] | None = None
        self.ms: list[float] = []

    def decide(self, world: S.StepWorld, view: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        import torch
        from PIL import Image

        from mushin.model.sequence import layout_from_tags, segments
        from mushin.train.sft import autocast
        from mushin.uzumaki_adapter.planner import number_value

        pictures = world.pictures()
        images = {k: Image.open(io.BytesIO(v)).convert("RGB")
                  for k, v in pictures.items() if v is not None}
        record = B.make_record(world.scene, world, len(world.history), view, {},
                               B._history(world.history), {}, {}, {}, {}, None)
        swapped, self.last_images = self.last_images, images
        record, images = knock(record, images, self.knockout, self.rng, swapped)
        started = time.perf_counter()
        backbone = self.model.backbone
        encoded = backbone.encode(segments(record, B.CARDS, images, None, self.results,
                                           backbone.object_patches, backbone.pointing,
        getattr(backbone, "short_text", False)))
        layout = layout_from_tags(encoded.tags)
        with torch.no_grad(), autocast(self.device):
            prediction = self.model(backbone.collate([encoded]), [layout])[0]
        best = int(prediction.choice.float().argmax())
        self.ms.append(1000 * (time.perf_counter() - started))
        chosen = layout.option_ids[best].split("@")[0]
        if chosen == "abstain":
            return "report", {"outcome": "stuck"}
        schema = P.card(chosen)["input_schema"]["properties"]
        params: dict[str, Any] = {}
        for index, name, logits in prediction.numbers:
            if index == best:
                params[name] = round(number_value(logits, schema[name]), 4)
        for index, name, logits in prediction.enums:
            if index == best:
                params[name] = schema[name]["enum"][int(logits.float().argmax())]
        return chosen, params


# ------------------------------------------------------------------------------ whole goals
def test_scenes(per_cell: int, variants: Iterable[str]) -> list[tuple[str, S.StepScene]]:
    """``per_cell`` scenes for each kind of trouble in each variant, from the test family."""
    out = []
    for variant in variants:
        counts: dict[str, int] = defaultdict(int)
        index = 0
        limit = 40 * per_cell * len(B.TROUBLE_WEIGHTS)
        while min(counts[t] for t in B.TROUBLE_WEIGHTS) < per_cell and index < limit:
            scene = B.sample_scene(index, B.TEST_FAMILY, variant)
            index += 1
            if counts[scene.trouble] >= per_cell:
                continue
            settled = B.settle(scene)
            if settled is None:
                continue
            counts[scene.trouble] += 1
            out.append((variant, settled))
    return out


def right_report(world: S.StepWorld) -> str:
    return B._right_report(world.scene, world.key, world)


def play(scene: S.StepScene, decider: Any, frames: bool) -> dict[str, Any]:
    world = scene.world(frames=frames)
    outcome, steps, ms = "timeout", 0, []
    for _ in range(B.MAX_DECISIONS):
        view = world.view()
        started = time.perf_counter()
        step, params = decider.decide(world, view)
        ms.append(1000 * (time.perf_counter() - started))
        steps += 1
        if step == "report":
            outcome = params.get("outcome", "stuck")
            break
        world.act(step, params)
    right = right_report(world)
    disturbed = world.others_disturbed()
    met = world.goal_met()
    handled = outcome == right and (outcome != "done" or met) and not disturbed
    world.camera.close()
    return {"scene": scene.scene_id, "trouble": scene.trouble, "goal": scene.goal,
            "body": scene.body, "described_by": world.key["described_by"], "outcome": outcome,
            "right": right, "handled": handled, "goal_met": met, "wrong_drawer": bool(disturbed),
            "early_stop": outcome not in (right, "timeout"), "over_try": outcome == "timeout",
            "decisions": steps, "ms_per_decision": round(statistics.median(ms), 1)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        return {"n": n, "handled": round(sum(r["handled"] for r in rs) / max(n, 1), 3),
                "early_stop": round(sum(r["early_stop"] for r in rs) / max(n, 1), 3),
                "over_try": round(sum(r["over_try"] for r in rs) / max(n, 1), 3),
                "wrong_drawer": round(sum(r["wrong_drawer"] for r in rs) / max(n, 1), 3),
                "decisions": round(statistics.fmean(r["decisions"] for r in rs), 2) if rs else 0}

    out: dict[str, Any] = {"all": rate(rows)}
    for key in ("variant", "trouble", "goal", "described_by", "body"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[str(r[key])].append(r)
        out[key] = {k: rate(v) for k, v in sorted(groups.items())}
    out["ms_per_decision"] = round(statistics.median(r["ms_per_decision"] for r in rows), 1)
    return out


def run(deciders: list[Any], per_cell: int, variants: list[str], frames: bool
        ) -> dict[str, Any]:
    scenes = test_scenes(per_cell, variants)
    report: dict[str, Any] = {"scenes": len(scenes), "per_cell": per_cell, "variants": variants}
    for decider in deciders:
        rows = []
        for variant, scene in scenes:
            try:
                rows.append({**play(scene, decider, frames), "variant": variant})
            except Exception as error:  # noqa: BLE001 - one broken scene must not stop the run
                print(f"{decider.name} {scene.scene_id}: {type(error).__name__}: {error}",
                      file=sys.stderr)
        report[decider.name] = summarise(rows)
        report[decider.name]["rows"] = rows
        print(decider.name, json.dumps(report[decider.name]["all"]), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.steps.evaluate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--deciders", default="teacher,blind,retry")
    r.add_argument("--checkpoint", type=Path)
    r.add_argument("--device", default="cpu")
    r.add_argument("--knockouts", default="real")
    r.add_argument("--per-cell", type=int, default=20)
    r.add_argument("--variants", default=",".join(B.VARIANTS))
    r.add_argument("--out", type=Path, required=True)
    o = parser.parse_args(argv)
    deciders: list[Any] = []
    for name in o.deciders.split(","):
        if name == "mushin":
            deciders += [Mushin(o.checkpoint, o.device, k) for k in o.knockouts.split(",")]
        else:
            deciders.append({"teacher": Teacher, "blind": Blind, "retry": Retry}[name]())
    frames = any(isinstance(d, Mushin) for d in deciders)
    report = run(deciders, o.per_cell, o.variants.split(","), frames)
    o.out.parent.mkdir(parents=True, exist_ok=True)
    o.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
