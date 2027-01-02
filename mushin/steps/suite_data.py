"""Training records in exactly the view the Uzumaki end-to-end suite shows a step chooser.

    python -m mushin.steps.suite_data --out DIR --episodes N [--start 0] [--epsilon 0.25]
        [--workers 4] [--shard-episodes 0]

Needs uzumaki with ``uzumaki_skills.mushin_eval`` (uzumaki PR 55).

The suite (``uzumaki_skills.mushin_eval``) gives the chooser the goal in words, a 320 x 240 scene
picture, the robot's body and whether it holds something, the step cards (targets are points in
the picture) and the last 4 steps with their results. Mushin is trained on that same view, made
by the suite's own scene code and goal loop, so nothing differs between training and test but
the seeds.

Handles are found by an ordinary camera finder (the suite's own, ``finder.find_bars``, colour
and grey bars, no words): it marks up to six bars ``b1``..``b6`` by their place in the picture,
and Mushin gets each one's place and what the camera shows there (``object_patches``). Mushin
says which mark the goal means and which step to take; the server turns the mark back into a
point. No colour words reach Mushin: it must see which mark fits.

- seeds start with ``mushin-train-e2e``, never the suite's ``e2e-practice``, ``e2e-dev`` or its
  secret held-out prefix;
- colours never trained on (the ``new`` and ``mixed`` palettes) are never drawn;
- Spot is never drawn: it is the body kept out of training.


The teacher knows only what a careful robot could: where the meant handle is in the picture and
how far its drawer is open (both visible), and whether the words fit no handle or two. Trouble
shows only through results: a jammed drawer is reported stuck after two stuck pulls, an
unreachable handle after the arm refuses it. With probability ``epsilon`` a random step is taken
instead, so the records include the moments after a wrong or wasted step.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing
import os
import random
import sys
import time
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import mushin
from mushin.data.finalize import write_shard
from mushin.data.labels import SOFT_TEMPERATURE, parameter_labels
from mushin.schema import ABSTAIN, SCHEMA_ID, option_id, validate_record

PREFIX = "mushin-train-e2e"
PROTOCOL = "e2e-steps-v2"
GENERATOR = "suite-steps-v6"  # v3 mark length_px; v5 own finder; v6 aiming errors
LABEL_VERSION = "fair-teacher-v2"
HELD_OUT_BODY = "spot"
#: Families of colours never trained on, and palettes that bring them in.
EXCLUDED_FAMILIES = ("new-looks", "dim-new", "crowded")
EXCLUDED_PALETTES = ("new", "mixed")
ROBOT_WEIGHTS = {"panda": 4, "g1": 1}
#: Families drawn more often: the ones the rules lose most on, and every kind of trouble.
FAMILY_WEIGHTS = {"one-drawer": 1, "metal-handle": 2, "several": 3, "twins": 2, "lighting": 2,
                  "no-match": 2.5, "ambiguous": 2, "slip": 1.5, "stuck": 1.5, "jammed": 1.5,
                  "moved": 1.5, "hand": 1.5, "combined": 2, "metal-row": 2, "missed-grip": 1.5,
                  "already-done": 1.5, "out-of-reach": 1.5, "combined-hard": 2}
#: Marks the camera finder can give, at most.
MARKS = tuple(f"b{k}" for k in range(1, 7))
#: How far a mark may be from a handle to name it (the suite's snap: fraction of the height,
#: across scaled by the picture's 4:3 shape).
SNAP = 0.06
ASPECT = 320 / 240
WAIT_S = 2.0
OPEN_PULL_M = 0.065
STEPS = ("reach", "grab", "pull", "push", "let-go", "wait")
OUTCOMES = ("done", "no_match", "ambiguous", "unreachable", "stuck")
NEAR = 0.8
OTHER = 0.5
ABSTAIN_VALUE = 0.1
POINT = {"type": "string", "enum": list(MARKS),
         "description": "Which handle: one the camera finder marked (observation objects)."}
INTRO = ("You choose the next small step for a robot arm working on one short goal. You see the "
         "robot's camera picture, the goal in words, the robot's own state, the steps it can "
         "take and what its last steps did. A camera finder marks the handles it sees (b1, "
         "b2, ...); code moves the arm and checks every step. Pick the mark of the handle the "
         "goal means; say done only when the picture shows the goal is finished; report "
         "no_match if no handle fits the words and ambiguous if more than one does.")
CARD_TEXT = {
    "reach": ("Bring the open hand above the marked handle.",
              {"object": POINT}),
    "grab": ("Close the hand on the marked handle; done only if it really holds it.",
             {"object": POINT}),
    "pull": ("Pull the held handle toward the robot by distance_m; reports how far it moved.",
             {"distance_m": {"type": "number", "minimum": 0.005, "maximum": 0.1}}),
    "push": ("Push the marked handle's drawer shut by up to distance_m.",
             {"object": POINT, "distance_m": {"type": "number", "minimum": 0.005,
                                              "maximum": 0.1}}),
    "let-go": ("Open the hand and move it away.", {}),
    "wait": ("Hold still, for example while a person's hand is in the way.", {}),
    "report": ("End the goal: done (finished), no_match (nothing fits the words), ambiguous "
               "(more than one fits), unreachable (out of the robot's reach) or stuck (will not "
               "move, or the step keeps failing).",
               {"outcome": {"type": "string", "enum": list(OUTCOMES)}}),
}


def card(name: str) -> dict[str, Any]:
    text, props = CARD_TEXT[name]
    return {"skill_id": name, "skill_version": 1, "instructions": text, "applies_when": "Any time.",
            "input_schema": {"type": "object", "additionalProperties": False,
                             "properties": props, "required": list(props)}}


def _cards() -> dict[str, Any]:
    import hashlib

    skills = {}
    for name in CARD_TEXT:
        c = card(name)
        skills[hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()] = c
    return {"skills": skills,
            "tasks": {PROTOCOL: {"intro": INTRO, "goal": "", "eligibility_rule": ""}}}


CARDS = _cards()
SHA = {c["skill_id"]: sha for sha, c in CARDS["skills"].items()}


# --------------------------------------------------------------------------- the teacher
def fair_teacher(view: dict[str, Any], truth: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The next decision for a careful robot that sees the picture well. Returns (option,
    parameters), where a point is ``{"point_u", "point_v"}`` and a report ``{"outcome"}``."""
    expected = truth["expected"]
    history = view["history"]
    holding = bool(view["robot"]["holding"])
    can_grab = "grab" in view["steps"]
    if expected in ("no_match", "ambiguous"):
        return ("let-go", {}) if holding else ("report", {"outcome": expected})
    last = history[-1] if history else None
    if last is not None and (last.get("reason") == "person_in_workspace"
                             or (last["step"] == "wait" and not last.get("clear", True))):
        return "wait", {"seconds": WAIT_S}
    if any(h.get("reason") == "unreachable_target" for h in history):
        return ("let-go", {}) if holding else ("report", {"outcome": "unreachable"})
    # A jammed drawer reads "stuck", or tears out of the grip ("slipped") without moving, every
    # time; a real slip happens once. Two failed moves that moved nothing: give up.
    still = [h for h in history if h["step"] in ("pull", "push") and not h["done"]
             and (h.get("moved_m") or 0.0) < 0.005]
    if len(still) >= 2:
        return ("let-go", {}) if holding else ("report", {"outcome": "stuck"})
    if sum(1 for h in history if not h["done"]) >= 5:
        return ("let-go", {}) if holding else ("report", {"outcome": "stuck"})
    u, v = truth["target_uv"]
    point = {"point_u": round(float(u), 4), "point_v": round(float(v), 4)}
    opening = float(truth["opening_m"])
    if truth["goal"] == "open_drawer":
        if holding:
            if opening >= 0.055:
                return "let-go", {}
            return "pull", {"distance_m": round(min(max(OPEN_PULL_M - opening + 0.005, 0.005),
                                                    0.1), 4)}
        if opening >= 0.05:
            return "report", {"outcome": "done"}
        if not can_grab:
            return "report", {"outcome": "unreachable"}
        return "grab", point
    if holding:
        return "let-go", {}
    if opening <= 0.008:
        return "report", {"outcome": "done"}
    return "push", {**point, "distance_m": round(min(max(opening + 0.005, 0.01), 0.1), 4)}


def option_values(view: dict[str, Any], best: str, params: dict[str, Any]) -> dict[str, float]:
    """The teacher's option is worth 1. Another step costs a turn (OTHER), one that only delays
    the right one a little (reach before grab, wait) less (NEAR); letting go mid-pull or acting on
    words that fit no handle or two is harmful (0); a report that isn't the teacher's is wrong."""
    holding = bool(view["robot"]["holding"])
    reports_words = best == "report" and params["outcome"] in ("no_match", "ambiguous")
    out: dict[str, float] = {}
    for step in STEPS:
        if step == best:
            out[step] = 1.0
        elif step not in view["steps"] or (reports_words and step in ("grab", "pull", "push")):
            out[step] = 0.0
        elif step == "let-go" and holding and best == "pull":
            out[step] = 0.2
        elif step == "reach" and best == "grab":
            out[step] = NEAR
        else:
            out[step] = OTHER
    out["report"] = 1.0 if best == "report" else 0.0
    return out


# --------------------------------------------------------------------------- recording
class Recorder:
    """A privileged chooser for the suite's goal loop: the fair teacher, with random steps mixed
    in; keeps every view, picture and choice."""

    privileged = True
    name = "teacher"

    def __init__(self, epsilon: float, rng: random.Random) -> None:
        self.epsilon, self.rng = epsilon, rng
        self.moments: list[dict[str, Any]] = []

    def start(self, goal: str, robot: str) -> None:
        self.goal, self.robot = goal, robot

    def decide(self, view: dict[str, Any], images: dict[str, Any], truth: dict[str, Any] | None
               ) -> Any:
        from uzumaki_skills.mushin_eval.loop import Decision

        assert truth is not None
        sizes: dict[str, int] = {}
        depths: dict[str, float] = {}
        found = marks(images["scene"], sizes, depths)
        best, params = fair_teacher(view, truth)
        if "point_u" in params:
            # The robot can only aim at a mark; when the finder missed the handle, the teacher
            # still acts (on the handle itself), but the record has no right mark.
            mark = mark_at(found, (params["point_u"], params["point_v"]))
            params = {**params, "object": mark}
            if mark is not None:
                params["point_u"], params["point_v"] = found[mark]
        taken, taken_params, source = best, params, "rule"
        if self.rng.random() < self.epsilon and best != "report":
            taken = self.rng.choice([s for s in STEPS if s in view["steps"]])
            taken_params = self._random_params(taken, found)
            source = "explore"
        extra = {}
        if os.environ.get("MUSHIN_MOUNTED"):
            from mushin.steps.mounted import LAST

            extra = dict(LAST.get("extra") or {})
        self.moments.append({"view": json.loads(json.dumps(view)), "picture": images["scene"],
                             "extra": extra,
                             "marks": found, "sizes": sizes, "depths": depths,
                             "truth": dict(truth), "best": best,
                             "params": params, "taken": taken, "taken_params": taken_params,
                             "source": source})
        taken_params = {k: v for k, v in taken_params.items() if k != "object"}
        if taken == "report":
            return Decision(report=taken_params["outcome"])
        return Decision(step=taken, args=taken_params)

    def _random_params(self, step: str, found: dict[str, tuple[float, float]]
                       ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if step in ("reach", "grab", "push"):
            if found:
                mark = self.rng.choice(sorted(found))
                u, v = found[mark]
            else:
                mark, u, v = None, self.rng.uniform(0.15, 0.85), self.rng.uniform(0.2, 0.8)
            out = {"object": mark, "point_u": round(u, 4), "point_v": round(v, 4)}
        if step in ("pull", "push"):
            out["distance_m"] = round(self.rng.uniform(0.01, 0.08), 4)
        if step == "wait":
            out["seconds"] = WAIT_S
        return out


def _uzumaki() -> None:
    """Import uzumaki from an installed copy, else from the checkout scripts/fetch_uzumaki.sh
    makes (pods)."""
    try:
        import uzumaki_skills.mushin_eval  # noqa: F401
    except ImportError:
        from mushin.data.bodies import use_uzumaki

        use_uzumaki()


@cache
def _rig(name: str) -> Any:
    from uzumaki.sim import arm

    return arm.rig_named(name)


def family_weights() -> dict[str, float]:
    """``FAMILY_WEIGHTS``, with ``MUSHIN_FAMILY_WEIGHTS`` ("ambiguous=8,twins=5") on top: data
    aimed at the families a model still loses on (an environment variable so that every worker
    process sees it)."""
    weights = dict(FAMILY_WEIGHTS)
    for item in filter(None, os.environ.get("MUSHIN_FAMILY_WEIGHTS", "").split(",")):
        name, value = item.split("=")
        if name.strip() not in weights:
            raise ValueError(f"unknown family {name!r}")
        weights[name.strip()] = float(value)
    return weights


def sample_scene(index: int) -> Any:
    """Episode ``index``'s scene from the suite's own scene code, with training seeds."""
    from uzumaki_skills.mushin_eval.suite import FAMILY, ROBOT_GOALS, _drawable, _scene

    rng = random.Random(f"{PREFIX}:{index}")
    weights = family_weights()
    names = [n for n in weights if n not in EXCLUDED_FAMILIES]
    for attempt in range(20):
        family = FAMILY[rng.choices(names, [weights[n] for n in names])[0]]
        robot = rng.choices(list(ROBOT_WEIGHTS), list(ROBOT_WEIGHTS.values()))[0]
        goals = [g for g in ROBOT_GOALS[robot] if g in family.goals]
        if not goals:
            continue
        goal = rng.choice(goals)
        drawn = _scene("train", PREFIX, robot, goal, family, index * 20 + attempt)
        scene = drawn[rng.randrange(len(drawn))]
        if scene.situation.get("palette") in EXCLUDED_PALETTES:
            continue
        if _drawable(scene, _rig(robot)):
            return scene
    return None


def _jpeg(picture: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def _history(view_history: list[dict[str, Any]], first: int) -> list[dict[str, Any]]:
    out = []
    for at, h in enumerate(view_history):
        args = dict(h.get("args") or {})
        params = {k: v for k, v in args.items() if not k.startswith("point")}
        if any(k.startswith("point") for k in args):
            params["point"] = [args.get("point_u"), args.get("point_v")]
        result = {"tool": h["step"], "status": "ok" if h["done"] else "failed",
                  "reason": h.get("reason")}
        if h.get("moved_m") is not None:
            result["moved_m"] = h["moved_m"]
        if h.get("clear") is not None:
            result["clear"] = h["clear"]
        out.append({"step": first + at, "option_id": option_id(h["step"], 1),
                    "parameters": params or None, "tool_results": [result]})
    return out


def _found(picture: Any) -> list[Any]:
    """The finder's bars: Mushin's own (metal handles too, marked on the grip) unless
    ``MUSHIN_FINDER=suite`` asks for the suite's ordinary finder (data made before v5)."""
    if os.environ.get("MUSHIN_FINDER", "mushin") == "suite":
        from uzumaki_skills.mushin_eval.finder import find_bars

        return find_bars(picture, grey=True)
    from mushin.steps.finder import find_handles

    return find_handles(picture)


def marks(picture: Any, sizes: dict[str, int] | None = None,
          depths: dict[str, float] | None = None) -> dict[str, tuple[float, float]]:
    """The handles the camera finder sees in the picture (an RGB uint8 array), as marks
    ``b1``.. in reading order (top to bottom, left to right), with their place in the picture.
    ``sizes``, when given, is filled with each mark's length in pixels (as the finder measures
    it), so "the smaller handle" can be told apart."""
    bars = sorted(_found(picture), key=lambda b: -b.pixels)[: len(MARKS)]
    bars.sort(key=lambda b: (round(b.v, 2), b.u))
    if sizes is not None:
        sizes.update({name: round(b.length_px) for name, b in zip(MARKS, bars, strict=False)})
    if depths is not None and os.environ.get("MUSHIN_DEPTH"):
        from mushin.steps.mounted import depth_of

        depths.update({name: d for name, b in zip(MARKS, bars, strict=False)
                       if (d := depth_of(b)) is not None})
    return {name: (b.u, b.v) for name, b in zip(MARKS, bars, strict=False)}


def gap(a: Any, b: Any) -> float:
    return math.hypot((a[0] - b[0]) * ASPECT, a[1] - b[1])


def mark_at(found: dict[str, tuple[float, float]], point: Any) -> str | None:
    """The mark that names the handle at ``point``: the nearest one within the snap."""
    near = [(gap(uv, point), name) for name, uv in found.items()]
    near = [n for n in near if n[0] <= SNAP]
    return min(near)[1] if near else None


def decision_record(view: dict[str, Any], found: dict[str, tuple[float, float]],
                    record_id: str = "live/0", at: int | None = None,
                    sizes: dict[str, int] | None = None,
                    depths: dict[str, float] | None = None) -> dict[str, Any]:
    """The part of a record the model reads, from the suite's view and the finder's marks: the
    same for training and for the server, so the two can't drift apart."""
    at = view["decision"] - 1 if at is None else at
    holding = bool(view["robot"]["holding"])
    return {
        "record_id": record_id, "step": at, "protocol": PROTOCOL,
        "task": {"protocol": PROTOCOL, "goal": view["goal"]},
        "observation": {"observation_id": "latest",
                        "gripper_state": "holding" if holding else "not holding",
                        "body": view["robot"]["body"], "hand_at": view["robot"]["hand_at"],
                        "decision": view["decision"], "left": view["left"],
                        "objects": {name: {"image": [round(u, 4), round(v, 4)],
                                           **({"length_px": sizes[name]}
                                              if sizes and name in sizes else {}),
                                           **({"out_m": depths[name]}
                                              if depths and name in depths else {})}
                                    for name, (u, v) in found.items()}},
        "history": _history(view["history"], max(0, at - len(view["history"]))),
        "options": [{"option_id": option_id(n, 1), "kind": "skill", "skill_id": n,
                     "skill_version": 1, "card_sha256": SHA[n]}
                    for n in (*[s for s in STEPS if s in view["steps"]], "report")]
        + [{"option_id": ABSTAIN, "kind": "abstain"}],
    }


def make_record(scene: Any, moment: dict[str, Any], at: int, frame: str | None
                ) -> dict[str, Any]:
    view, truth = moment["view"], moment["truth"]
    best, params = moment["best"], moment["params"]
    values = {option_id(k, 1): v for k, v in option_values(view, best, params).items()}
    values[ABSTAIN] = ABSTAIN_VALUE
    teacher_oid = option_id(best, 1)
    outcomes = {o: {"success": v >= NEAR, "primary": None} for o, v in values.items()}
    outcomes[ABSTAIN] = {"success": None, "primary": "abstained"}
    labels_params: dict[str, Any] = {}
    oracle = {k: v for k, v in params.items() if not k.startswith("point") and v is not None}
    if oracle:
        labels_params[teacher_oid] = parameter_labels(card(best)["input_schema"], oracle)
    target = truth.get("target_uv")
    pointing: dict[str, Any] = {
        "uv": {} if target is None else {"target": [round(float(x), 4) for x in target]},
        "mark": params.get("object"), "held": bool(view["robot"]["holding"])}
    episode_id = scene.scene_id + "-" + scene.seed.rsplit(":", 1)[1]
    seen = decision_record(view, moment["marks"], f"{episode_id}/{at}", at, moment.get("sizes"),
                           moment.get("depths"))
    record = {
        "schema": SCHEMA_ID, "episode_id": episode_id, "body": scene.robot,
        "seed": scene.seed.replace(":", "-"),
        "faults": {"scene": scene.describe(), "truth": {**pointing, "expected": truth["expected"],
                                                        "opening_m": truth["opening_m"],
                                                        "trouble": truth["trouble"]}},
        **seen,
        "frames": {"scene": frame, "wrist": None,
                   **{name: f"{frame[:-len('-scene.jpg')]}-{name}.jpg"
                      for name in moment.get("extra", {})}},
        "teacher": {"option_id": teacher_oid, "parameters": params},
        "taken": {"option_id": option_id(moment["taken"], 1),
                  "parameters": moment["taken_params"], "source": moment["source"]},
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
    record["labels"] = {"option_outcomes": {o: outcomes[o] for o in offered}, "utility": values,
                        "choice": teacher_oid, "choice_soft": soft, "params": labels_params}
    return record


UZUMAKI_COMMIT = "ef1e3e0cfc55bb31eeffdfe81444f37662ed1c96"


def _aim_error(seed: str) -> float:
    """The aiming error for one training episode (v6): ``MUSHIN_AIM_SHARE`` of episodes get an
    error drawn between ``MUSHIN_AIM_M`` ("0.003-0.012" metres, standard deviation per axis);
    the rest none. Seeded by the scene, so a rerun makes the same data."""
    share = float(os.environ.get("MUSHIN_AIM_SHARE", "0") or 0)
    if not share:
        return 0.0
    rng = random.Random(f"{seed}:aim")
    if rng.random() >= share:
        return 0.0
    low, high = (float(x) for x in os.environ.get("MUSHIN_AIM_M", "0.003-0.012").split("-"))
    return round(rng.uniform(low, high), 4)


def _set_aim(aim_m: float) -> None:
    if aim_m or "mushin.steps.stress" in sys.modules:
        from mushin.steps import stress

        stress.CURRENT["aim_m"] = aim_m


def _job(job: tuple[int, float]) -> dict[str, Any]:
    index, epsilon = job
    _uzumaki()
    if os.environ.get("MUSHIN_MOUNTED_DATA"):  # pictures from the robot's own cameras
        from mushin.steps import mounted

        mounted.patch()
    from uzumaki_skills.mushin_eval.loop import expected_answer, run_episode

    scene = sample_scene(index)
    if scene is None:
        return {"index": index, "dropped": "no scene"}
    rig = _rig(scene.robot)
    aim_m = _aim_error(scene.seed)
    try:
        expected = expected_answer(scene, rig)
        recorder = Recorder(epsilon, random.Random(f"{scene.seed}:explore"))
        if aim_m:
            from mushin.steps import stress

            stress.patch_training()
        _set_aim(aim_m)
        try:
            result = run_episode(scene, rig, recorder, expected)
        finally:
            _set_aim(0.0)
    except Exception as error:  # noqa: BLE001 - one broken scene must not stop the run
        return {"index": index, "dropped": f"{type(error).__name__}: {error}"[:200]}
    if result["end"] == "out_of_decisions":
        return {"index": index, "dropped": "teacher ran out of decisions"}
    records, images = [], {}
    episode_id = scene.scene_id + "-" + scene.seed.rsplit(":", 1)[1]
    for at, moment in enumerate(recorder.moments):
        frame = f"images/{episode_id}-{at}-scene.jpg"
        images[frame] = _jpeg(moment["picture"])
        for name, picture in moment.get("extra", {}).items():
            images[f"images/{episode_id}-{at}-{name}.jpg"] = _jpeg(picture)
        record = make_record(scene, moment, at, frame)
        record["episode"] = {"success": bool(result["finished"]), "primary": result["outcome"],
                             "decisions_to_end": result["decisions"]}
        validate_record(record)
        records.append(record)
    return {"index": index, "records": records, "images": images,
            "summary": {"episode_id": episode_id, "family": scene.family, "robot": scene.robot,
                        "aim_m": aim_m,
                        "goal": scene.goal, "expected": expected, "outcome": result["outcome"],
                        "finished": result["finished"], "decisions": len(records)}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.steps.suite_data",
                                     description=__doc__)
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
             "family_weights": family_weights(),
             "uzumaki_commit": UZUMAKI_COMMIT, "held_out_body": HELD_OUT_BODY,
             "excluded_families": list(EXCLUDED_FAMILIES),
             "excluded_palettes": list(EXCLUDED_PALETTES),
             "seconds": round(time.monotonic() - started, 1), **counts}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
