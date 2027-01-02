"""Training records from tabletop goals: the fair teacher plays each goal (with random steps
mixed in) and every decision becomes one record, with every camera's picture.

Run: ``python -m mushin.table.data --out DIR --episodes N [--workers 8]``. Records use the
decision schema of the drawer steps (``mushin.steps.suite_data``), protocol ``table-steps-v1``.
What the model reads comes from ``decision_record``, which the server uses too, so training and
serving cannot drift apart.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import multiprocessing
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mushin
from mushin.table import loop as L
from mushin.table import scene as S
from mushin.table import world as W

PROTOCOL = "table-steps-v1"
PREFIX = "mushin-train-table"
GENERATOR = "table-steps-v1"
LABEL_VERSION = "table-teacher-v1"
SCHEMA_ID = "mushin.decision/1.0"
HELD_OUT_BODY = "spot"
ROBOT_WEIGHTS = {"panda": 3, "g1": 1}
#: Each goal's camera set: all the robot's cameras, or its main one alone, so Mushin learns
#: to work with one view and with two.
ONE_CAMERA_SHARE = 0.3
NEAR, OTHER, ABSTAIN_VALUE, SOFT_TEMPERATURE = 0.8, 0.5, 0.1, 0.25
ABSTAIN = "abstain"

POINT = {"type": "string", "enum": list(W.MARKS),
         "description": "A thing the camera finder marked (observation objects)."}
INTRO = ("You choose the next small step for a robot working on one short tabletop goal. You see "
         "the pictures from the cameras mounted on the robot (each named; a late one is an older "
         "frame), the goal in words, the robot's own state and grip opening, what its hand felt "
         "and what its last steps did. A camera finder marks the things it sees (b1, b2, ...), "
         "one mark per thing even when two cameras see it, with its measured width. Code moves "
         "the arm and checks every step. Pick the marks the goal means; say done only when the "
         "pictures show the goal is finished; hand the goal back with a reason when it cannot be "
         "done: no_match, ambiguous, unreachable, too_heavy, cannot_grip (wider than the hand "
         "opens, or keeps slipping) or stuck.")
CARD_TEXT = {
    "pick": ("Grasp the marked thing and lift it; done only if the hand really holds it.",
             {"object": POINT}),
    "place": ("Put the held thing down on the marked mat or on top of the marked thing.",
              {"object": POINT}),
    "slide": ("Push the marked thing along the table toward the other marked thing or mat.",
              {"object": POINT, "to": POINT}),
    "press": ("Press the marked button down.", {"object": POINT}),
    "let-go": ("Open the hand where it is and move it away.", {}),
    "wait": ("Hold still, for example while a person's hand is in the way.", {}),
    "report": ("End the goal: done, or hand it back with the reason.",
               {"outcome": {"type": "string", "enum": list(L.OUTCOMES)}}),
}
STEPS = tuple(L.STEPS)


def card(name: str) -> dict[str, Any]:
    text, props = CARD_TEXT[name]
    return {"skill_id": name, "skill_version": 1, "instructions": text, "applies_when": "Any time.",
            "input_schema": {"type": "object", "additionalProperties": False,
                             "properties": props, "required": list(props)}}


def _cards() -> dict[str, Any]:
    skills = {}
    for name in CARD_TEXT:
        c = card(name)
        skills[hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()] = c
    return {"skills": skills,
            "tasks": {PROTOCOL: {"intro": INTRO, "goal": "", "eligibility_rule": ""}}}


CARDS = _cards()
SHA = {c["skill_id"]: sha for sha, c in CARDS["skills"].items()}


def option_id(name: str, version: int = 1) -> str:
    return f"{name}@{version}"


# --------------------------------------------------------------------------- what Mushin reads
def _history(view_history: list[dict[str, Any]], first: int) -> list[dict[str, Any]]:
    out = []
    for at, h in enumerate(view_history):
        params = dict(h.get("args") or {}) or None
        result: dict[str, Any] = {"tool": h["step"], "status": "ok" if h["done"] else "failed",
                                  "reason": h.get("reason")}
        for key in ("clear", "felt"):
            if h.get(key) is not None:
                result[key] = h[key]
        out.append({"step": first + at, "option_id": option_id(h["step"]),
                    "parameters": params, "tool_results": [result]})
    return out


def decision_record(view: dict[str, Any], record_id: str = "live/0",
                    at: int | None = None) -> dict[str, Any]:
    """The part of a record the model reads, from a tabletop view (``loop.build_view``)."""
    at = view["decision"] - 1 if at is None else at
    robot = view["robot"]
    objects = {}
    for name, mark in view["marks"].items():
        camera, (u, v) = next(iter(mark["seen_by"].items()))
        objects[name] = {"image": [u, v], "camera": camera, "seen_by": sorted(mark["seen_by"]),
                         "length_px": mark["size_px"], "width_m": mark["width_m"]}
    return {
        "record_id": record_id, "step": at, "protocol": PROTOCOL,
        "task": {"protocol": PROTOCOL, "goal": view["goal"]},
        "observation": {"observation_id": "latest",
                        "gripper_state": "holding" if robot["holding"] else "not holding",
                        "body": robot["body"], "grip_max_m": robot["grip_max_m"],
                        "cameras": [{"name": c["name"], **({"late": True} if c["late"] else {})}
                                    for c in view["cameras"]],
                        "decision": view["decision"], "left": view["left"],
                        "objects": objects},
        "history": _history(view["history"], max(0, at - len(view["history"]))),
        "options": [{"option_id": option_id(n), "kind": "skill", "skill_id": n,
                     "skill_version": 1, "card_sha256": SHA[n]}
                    for n in (*[s for s in STEPS if s in view["steps"]], "report")]
        + [{"option_id": ABSTAIN, "kind": "abstain"}],
    }


# --------------------------------------------------------------------------- labels
def option_values(view: dict[str, Any], best: str, params: dict[str, Any]) -> dict[str, float]:
    """The teacher's option is worth 1; waiting or letting go costs a turn (OTHER); acting on
    words that fit nothing or two things is harmful (0); a report that isn't the teacher's is
    wrong."""
    hand_back = best == "report" and params.get("outcome") != "done"
    out: dict[str, float] = {}
    for step in STEPS:
        if step == best:
            out[step] = 1.0
        elif step not in view["steps"] or (hand_back and step in ("pick", "slide", "press")):
            out[step] = 0.0
        else:
            out[step] = OTHER
    out["report"] = 1.0 if best == "report" else 0.0
    return out


def _parameter_labels(best: str, params: dict[str, Any]) -> dict[str, Any]:
    """Typed targets for the teacher's step (marks and the report's outcome)."""
    from mushin.data.labels import parameter_labels

    oracle = {k: v for k, v in params.items() if v is not None}
    return parameter_labels(card(best)["input_schema"], oracle)


class Recorder:
    """The fair teacher with random steps mixed in; keeps every view, picture and choice."""

    privileged = True
    name = "teacher"

    def __init__(self, epsilon: float, rng: random.Random) -> None:
        self.epsilon, self.rng = epsilon, rng
        self.moments: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None

    def start(self, goal: str, robot: str) -> None:
        self.goal, self.robot = goal, robot

    def keep(self, view: dict, pictures: dict, marks: dict, which: dict, truth: dict) -> None:
        self.pending = {"view": json.loads(json.dumps(view)), "pictures": dict(pictures),
                        "which": dict(which), "truth": dict(truth)}

    def decide(self, view: dict[str, Any], images: dict[str, Any], truth: Any) -> dict:
        best, params = L.teacher(view, truth)
        taken, taken_params, source = best, dict(params), "rule"
        if self.rng.random() < self.epsilon and best != "report":
            taken = self.rng.choice(STEPS)
            taken_params = self._random_params(taken, view)
            source = "explore"
        assert self.pending is not None
        self.moments.append({**self.pending, "best": best, "params": params, "taken": taken,
                             "taken_params": taken_params, "source": source})
        if taken == "report":
            return {"report": taken_params["outcome"]}
        return {"step": taken, "args": taken_params}

    def _random_params(self, step: str, view: dict[str, Any]) -> dict[str, Any]:
        marks = sorted(view["marks"])
        out: dict[str, Any] = {}
        if step in ("pick", "place", "slide", "press") and marks:
            out["object"] = self.rng.choice(marks)
        if step == "slide" and marks:
            out["to"] = self.rng.choice(marks)
        if step == "wait":
            out["seconds"] = L.WAIT_S
        return out


def make_record(scene: S.TableScene, moment: dict[str, Any], at: int,
                frames: dict[str, str]) -> dict[str, Any]:
    view, truth = moment["view"], moment["truth"]
    best, params = moment["best"], {k: v for k, v in moment["params"].items() if k != "seconds"}
    values = {option_id(k): v for k, v in option_values(view, best, params).items()}
    values[ABSTAIN] = ABSTAIN_VALUE
    teacher_oid = option_id(best)
    outcomes = {o: {"success": v >= NEAR, "primary": None} for o, v in values.items()}
    outcomes[ABSTAIN] = {"success": None, "primary": "abstained"}
    episode_id = f"{scene.scene_id}"
    seen = decision_record(view, f"{episode_id}/{at}", at)
    record = {
        "schema": SCHEMA_ID, "episode_id": episode_id, "body": scene.robot,
        "seed": scene.seed.replace(":", "-"),
        "faults": {"scene": scene.describe(),
                   "truth": {"expected": truth["expected"], "marks": moment["which"],
                             "target_mark": truth.get("target_mark"),
                             "dest_mark": truth.get("dest_mark")}},
        **seen,
        "frames": frames,
        "teacher": {"option_id": teacher_oid, "parameters": params},
        "taken": {"option_id": option_id(moment["taken"]),
                  "parameters": {k: v for k, v in moment["taken_params"].items()
                                 if k != "seconds"}, "source": moment["source"]},
        "labels": {}, "episode": {"success": None, "primary": None},
        "provenance": {"uzumaki_commit": UZUMAKI_COMMIT, "mushin_version": mushin.__version__,
                       "generator": GENERATOR, "label_version": LABEL_VERSION},
    }
    offered = {o["option_id"] for o in record["options"]}
    values = {o: v for o, v in values.items() if o in offered}
    weights = {o: math.exp((v - 1.0) / SOFT_TEMPERATURE) for o, v in values.items()}
    total = sum(weights.values())
    soft = {o: round(w / total, 6) for o, w in weights.items()}
    soft[teacher_oid] = round(soft[teacher_oid] + round(1.0 - sum(soft.values()), 6), 6)
    labels_params = {teacher_oid: _parameter_labels(best, params)} if params else {}
    record["labels"] = {"option_outcomes": {o: outcomes[o] for o in offered}, "utility": values,
                        "choice": teacher_oid, "choice_soft": soft, "params": labels_params}
    return record


UZUMAKI_COMMIT = "ef1e3e0cfc55bb31eeffdfe81444f37662ed1c96"


# --------------------------------------------------------------------------- episodes
def sample_scene(index: int) -> S.TableScene | None:
    """Training scene ``index``: robot by ``ROBOT_WEIGHTS`` (Spot held out), then a goal and a
    trouble family for it, training colours and shapes only."""
    rng = random.Random(f"{PREFIX}:{index}")
    robots = list(ROBOT_WEIGHTS)
    robot = rng.choices(robots, [ROBOT_WEIGHTS[r] for r in robots])[0]
    goal = rng.choice(S.goals(robot))
    only = [f for f in os.environ.get("MUSHIN_TABLE_FAMILIES", "").split(",") if f]
    fams = [f for f in S.families(goal) if f != "new-looks" and (not only or f in only)]
    family = rng.choice(fams or [f for f in S.families(goal) if f != "new-looks"])
    return S.draw(f"{PREFIX}:{index}", robot, goal, family)


def _jpeg(picture: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def _job(job: tuple[int, float]) -> dict[str, Any]:
    from mushin.schema import validate_record

    index, epsilon = job
    try:
        scene = sample_scene(index)
        if scene is None:
            return {"index": index, "dropped": "no scene"}
        rng = random.Random(f"{scene.seed}:explore")
        names = list(W.CAMERAS[scene.robot])
        cameras = tuple(names[:1]) if rng.random() < ONE_CAMERA_SHARE else tuple(names)
        recorder = Recorder(epsilon, rng)
        result = L.run_episode(scene, recorder, keep=recorder.keep, cameras=cameras)
    except Exception as error:  # noqa: BLE001 - one broken scene must not stop the run
        return {"index": index, "dropped": f"{type(error).__name__}: {error}"[:200]}
    if result["end"] == "out_of_decisions":
        return {"index": index, "dropped": "teacher ran out of decisions"}
    records, images = [], {}
    for at, moment in enumerate(recorder.moments):
        frames = {}
        for name, picture in moment["pictures"].items():
            path = f"images/{scene.scene_id.replace(':', '-')}-{at}-{name}.jpg"
            images[path] = _jpeg(picture)
            frames[name] = path
        record = make_record(scene, moment, at, frames)
        record["episode"] = {"success": bool(result["finished"]), "primary": result["outcome"],
                             "decisions_to_end": result["decisions"]}
        validate_record(record)
        records.append(record)
    return {"index": index, "records": records, "images": images,
            "summary": {"episode_id": scene.scene_id, "family": scene.family,
                        "robot": scene.robot, "goal": scene.goal, "cameras": list(cameras),
                        "expected": scene.expected, "outcome": result["outcome"],
                        "finished": result["finished"], "decisions": len(records)}}


def main(argv: list[str] | None = None) -> int:
    from mushin.data.finalize import write_shard

    parser = argparse.ArgumentParser(prog="python -m mushin.table.data", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-episodes", type=int, default=0)
    o = parser.parse_args(argv)
    out = o.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "cards.json").write_text(json.dumps(CARDS, indent=1, sort_keys=True))
    done = set()
    for path in out.glob("episodes*.jsonl"):
        for line in path.read_text().splitlines():
            done.add(json.loads(line).get("index"))
    jobs = [(i, o.epsilon) for i in range(o.start, o.start + o.episodes) if i not in done]
    counts: Counter[str] = Counter()
    pending: list[dict[str, Any]] = []
    shard = len(list(out.glob("shards/*")))
    started = time.monotonic()
    with (out / "records.partial.jsonl").open("a") as partial, \
            (out / "episodes.jsonl").open("a") as episodes, \
            multiprocessing.get_context("spawn").Pool(o.workers, maxtasksperchild=40) as pool:
        for n, result in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            if result.get("dropped"):
                counts["dropped"] += 1
                counts[f"dropped:{result['dropped'][:40]}"] += 1
                continue
            for path, data in result["images"].items():
                (out / path).write_bytes(data)
            for record in result["records"]:
                partial.write(json.dumps(record, sort_keys=True) + "\n")
            episodes.write(json.dumps({"index": result["index"], **result["summary"]}) + "\n")
            counts["episodes"] += 1
            counts["decisions"] += len(result["records"])
            counts[f"finished={result['summary']['finished']}"] += 1
            pending.extend(result["records"])
            if o.shard_episodes and counts["episodes"] % o.shard_episodes == 0:
                write_shard(out, shard, pending)
                shard += 1
                pending = []
            if n % 25 == 0:
                rate = counts["decisions"] / max(time.monotonic() - started, 1e-9)
                print(f"{n}/{len(jobs)} episodes, {counts['decisions']} decisions, "
                      f"{rate:.1f}/s", flush=True)
    if o.shard_episodes and pending:
        write_shard(out, shard, pending)
    stats = {"generator": GENERATOR, "label_version": LABEL_VERSION, "prefix": PREFIX,
             **counts}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
