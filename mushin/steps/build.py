"""Build step-choice decision records for short drawer goals.

    python -m mushin.steps.build --out DIR --episodes N [--start 0] [--family steps|stepstest]
        [--variant familiar|new_colors|new_look|unseen_body] [--epsilon 0.25] [--workers 4]
        [--shard-episodes 0] [--no-frames]

Needs uzumaki with ``uzumaki_skills.steps`` (PR 53) importable.

Each episode is one short goal on one robot with at most one kind of trouble
(``mushin.steps.scene.TROUBLES``). The teacher (``mushin.steps.policy.teacher``) drives it; with
probability ``epsilon`` a random step is run instead, so the records hold the moments after a
wrong or wasted step too. Every decision becomes one ``mushin.decision/1.0`` record:

- observation: each handle by id with its measured place, opening, whether it can be reached and
  where it is in the scene picture (as an object finder reports it); the hand's state; whether a
  person is in the way. No colours, sizes or answer key: those are in ``faults.truth``;
- history: the last 4 steps of this goal with their results and the robot's readings (holding,
  blocked, force low/normal/high/unknown);
- options: the 6 step cards, ``report`` (done, stuck, unreachable, no_match, ambiguous) and
  abstain; labels from ``mushin.steps.policy.values``.

``stepstest`` is never training data. Its variants: ``familiar`` (new scenes, Panda, training
colours and looks), ``new_colors`` (handle colours never in training), ``new_look`` (camera angle
and light never in training), ``unseen_body`` (Spot, which hooks the bar instead of gripping it,
and the Go1, which cannot grip a handle).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mushin
from mushin.data.finalize import write_shard
from mushin.data.labels import SOFT_TEMPERATURE, parameter_labels
from mushin.schema import ABSTAIN, SCHEMA_ID, option_id, validate_record
from mushin.steps import policy as P
from mushin.steps import scene as S

GENERATOR = "steps-v1"
LABEL_VERSION = "teacher-v1"
FAMILY, TEST_FAMILY = "steps", "stepstest"
HISTORY = 4
MAX_DECISIONS = 14
UZUMAKI_COMMIT = "b3e4fd8bc44a935265e53591470a8f7dfa51be99"
#: Kinds of trouble and how often each comes up.
TROUBLE_WEIGHTS = {
    "none": 3.0, "misgrasp": 2.0, "misgrasp_twice": 1.0, "slip": 2.0, "sticky": 2.0,
    "jammed": 2.0, "moved": 1.5, "hand": 1.5, "no_match": 1.5, "two_match": 1.5,
    "unreachable": 1.5, "already": 1.0, "wrong_held": 1.0,
}
#: Trouble that needs a grip; a close goal only pushes.
GRIP_TROUBLE = ("misgrasp", "misgrasp_twice", "slip", "wrong_held")
VARIANTS = ("familiar", "new_colors", "new_look", "unseen_body")
STEP_OPTIONS = (*P.STEPS, "report")


def sample_scene(index: int, family: str, variant: str = "familiar") -> S.StepScene:
    """The scene of episode ``index``; its seed decides everything, and the seeds of the two
    families never meet."""
    seed = f"mushin-train-{family}-{variant}-{index}"
    rng = random.Random(seed)
    goal = "open_drawer" if rng.random() < 0.7 else "close_drawer"
    kinds, weights = zip(*TROUBLE_WEIGHTS.items(), strict=True)
    trouble = rng.choices(kinds, weights)[0]
    if goal == "close_drawer" and trouble in GRIP_TROUBLE:
        trouble = rng.choice(("none", "sticky", "jammed", "hand"))
    body = "panda"
    if variant == "unseen_body":
        body = "go1" if trouble == "unreachable" else S.HELD_OUT_BODY
    elif trouble == "unreachable" and rng.random() < 0.5:
        body = rng.choice(("g1", "so101"))
    return S.StepScene(body=body, seed=seed, goal=goal, trouble=trouble,
                       several=rng.random() < 0.85, new_colors=variant == "new_colors",
                       new_look=variant == "new_look")


def settle(scene: S.StepScene, tries: int = 12) -> S.StepScene | None:
    """A version of ``scene`` whose target the arm can reach exactly when the trouble says it
    cannot (the lower drawer of a stack is out of reach for a hand from above)."""
    want_unreachable = scene.trouble == "unreachable"
    for k in range(tries):
        candidate = scene if k == 0 else S.StepScene(**{**scene.__dict__,
                                                        "seed": f"{scene.seed}r{k}"})
        try:
            world = candidate.world(frames=False)
        except ValueError:
            continue
        meant = world.key["meant"]
        if meant is None:
            return candidate
        reachable = next(h["reachable"] for h in world.handles() if h["id"] == meant)
        if reachable != want_unreachable:
            return candidate
    return None


def _cards() -> dict[str, Any]:
    skills = {}
    for name in STEP_OPTIONS:
        card = P.card(name)
        sha = hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()
        skills[sha] = card
    task = {"intro": P.INTRO, "goal": "", "eligibility_rule": ""}
    return {"skills": skills, "tasks": {P.PROTOCOL: task}}


CARDS = _cards()
SHA = {card["skill_id"]: sha for sha, card in CARDS["skills"].items()}


def _random_decision(view: dict[str, Any], meant: str | None, rng: random.Random
                     ) -> tuple[str, dict[str, Any]]:
    step = rng.choice(P.STEPS)
    ids = sorted(view["objects"])
    target = meant if meant is not None and rng.random() < 0.6 else rng.choice(ids)
    params: dict[str, Any] = {}
    if step in ("reach", "grab", "push"):
        params["object"] = target
    if step in ("pull", "push"):
        params["distance_m"] = round(rng.uniform(0.01, 0.08), 3)
    return step, params


def _history(world_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    first = max(0, len(world_history) - HISTORY)
    for at in range(first, len(world_history)):
        h = world_history[at]
        r = h["result"]
        out.append({"step": at, "option_id": option_id(h["step"], 1),
                    "parameters": dict(h["params"]) or None,
                    "tool_results": [{"tool": h["step"], "status": r["status"],
                                      "reason": r["reason"], "holding": r["holding"],
                                      "blocked": r["blocked"], "force": r["force"]}]})
    return out


def labels_for(view: dict[str, Any], history: list[dict[str, Any]], key: dict[str, Any],
               goal: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """``labels`` of the record and the teacher's choice."""
    values, best = P.values(view, history, key["meant"], key["ambiguous"], goal)
    values = {option_id(k, 1): v for k, v in values.items()}
    values[ABSTAIN] = P.ABSTAIN_VALUE
    teacher_oid = option_id(best["option"], 1)
    top = max(values.values())
    weights = {o: math.exp((v - top) / SOFT_TEMPERATURE) for o, v in values.items()}
    total = sum(weights.values())
    soft = {o: round(w / total, 6) for o, w in weights.items()}
    soft[teacher_oid] = round(soft[teacher_oid] + round(1.0 - sum(soft.values()), 6), 6)
    outcomes = {o: {"success": v >= 0.5, "primary": "teacher" if o == teacher_oid else None}
                for o, v in values.items()}
    outcomes[ABSTAIN] = {"success": None, "primary": "abstained"}
    params: dict[str, Any] = {}
    meant = key["meant"]
    oracle = dict(best["parameters"])
    for name in STEP_OPTIONS:
        schema = P.card(name)["input_schema"]
        chosen: dict[str, Any] = {}
        enum_success: dict[str, list[bool | None]] = {}
        if name == best["option"]:
            chosen = dict(oracle)
        if "object" in schema["properties"] and meant is not None and not key["ambiguous"]:
            chosen.setdefault("object", meant)
            enum_success["object"] = [h == meant for h in S.HANDLE_IDS]
        if "distance_m" in schema["properties"] and "distance_m" not in chosen and meant:
            opening = view["objects"][meant]["opening_m"]
            chosen["distance_m"] = round(min(max(
                (S.OPEN_TO_M - opening) if name == "pull" else opening, 0.005), 0.1), 3)
        if name == "report":
            outcome = (oracle["outcome"] if best["option"] == "report" else None)
            if outcome is None:
                continue
            chosen = {"outcome": outcome}
        labelled = parameter_labels(schema, chosen, enum_success)
        if labelled:
            params[option_id(name, 1)] = labelled
    labels = {"option_outcomes": outcomes, "utility": values, "choice": teacher_oid,
              "choice_soft": soft, "params": params}
    return labels, {"option_id": teacher_oid, "parameters": oracle}


def make_record(scene: S.StepScene, world: S.StepWorld, at: int, view: dict[str, Any],
                truth: dict[str, Any], history: list[dict[str, Any]], labels: dict[str, Any],
                teacher: dict[str, Any], taken: dict[str, Any], pictures: dict[str, Any],
                images: dict[str, bytes] | None) -> dict[str, Any]:
    """One ``mushin.decision/1.0`` record; frames go into ``images`` under their paths."""
    episode_id = scene.seed.removeprefix("mushin-train-")
    paths: dict[str, str | None] = {"scene": None, "wrist": None}
    for name, data in pictures.items():
        if data is not None:
            paths[name] = f"images/{episode_id}-{at}-{name}.jpg"
            if images is not None:
                images[paths[name]] = data
    return {
        "schema": SCHEMA_ID, "record_id": f"{episode_id}/{at}", "episode_id": episode_id,
        "step": at, "body": scene.body, "protocol": P.PROTOCOL, "seed": scene.seed,
        "faults": {"scene": dict(scene.__dict__), "truth": truth},
        "task": {"protocol": P.PROTOCOL, "goal": world.key["request"]},
        "observation": view, "history": history, "frames": paths,
        "options": [{"option_id": option_id(n, 1), "kind": "skill", "skill_id": n,
                     "skill_version": 1, "card_sha256": SHA[n]} for n in STEP_OPTIONS]
        + [{"option_id": ABSTAIN, "kind": "abstain"}],
        "teacher": teacher, "taken": taken, "labels": labels,
        "episode": {"success": None, "primary": None},
        "provenance": {"uzumaki_commit": UZUMAKI_COMMIT, "mushin_version": mushin.__version__,
                       "generator": GENERATOR, "label_version": LABEL_VERSION},
    }


def run_episode(scene: S.StepScene, epsilon: float, frames: bool, images: dict[str, bytes]
                ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    world = scene.world(frames=frames)
    rng = random.Random(scene.seed + ":explore")
    key = world.key
    episode_id = scene.seed.removeprefix("mushin-train-")
    records: list[dict[str, Any]] = []
    outcome = "timeout"
    for at in range(MAX_DECISIONS):
        view = world.view()
        truth = world.truth()
        history = _history(world.history)
        labels, teacher = labels_for(view, world.history, key, scene.goal)
        step, params = teacher["option_id"].split("@")[0], teacher["parameters"]
        source = "rule"
        if rng.random() < epsilon and step != "report":
            step, params = _random_decision(view, key["meant"], rng)
            source = "explore"
        pictures = world.pictures() if frames else {}
        record = make_record(scene, world, at, view, truth, history, labels, teacher,
                             {"option_id": option_id(step, 1), "parameters": params,
                              "source": source}, pictures, images)
        validate_record(record)
        records.append(record)
        if step == "report":
            outcome = params["outcome"]
            break
        world.act(step, params)
    world.camera.close()
    right = _right_report(scene, key, world)
    summary = {"success": outcome == right and (outcome != "done" or world.goal_met())
               and not world.others_disturbed(),
               "primary": outcome, "decisions_to_end": len(records)}
    for record in records:
        record["episode"] = dict(summary)
    return records, {"episode_id": episode_id, "trouble": scene.trouble, "body": scene.body,
                     "goal": scene.goal, "outcome": outcome, "right": right,
                     "success": summary["success"], "decisions": len(records)}


def _right_report(scene: S.StepScene, key: dict[str, Any], world: S.StepWorld) -> str:
    if key["ambiguous"]:
        return "ambiguous"
    if key["meant"] is None:
        return "no_match"
    if scene.trouble == "unreachable":
        return "unreachable"
    if scene.trouble == "jammed":
        return "stuck"
    return "done"


def _job(job: tuple[int, str, str, float, bool]) -> dict[str, Any]:
    index, family, variant, epsilon, frames = job
    started = time.process_time()
    scene = settle(sample_scene(index, family, variant))
    if scene is None:
        return {"index": index, "records": [], "images": {}, "dropped": "no layout"}
    images: dict[str, bytes] = {}
    try:
        records, summary = run_episode(scene, epsilon, frames, images)
    except Exception as error:  # a physics or planning failure drops the episode, not the run
        return {"index": index, "records": [], "images": {},
                "dropped": f"{type(error).__name__}: {error}"[:200]}
    if summary["outcome"] == "timeout":  # the teacher went round in circles: no labels to trust
        return {"index": index, "records": [], "images": {}, "dropped": "timeout"}
    return {"index": index, "records": records, "images": images, "summary": summary,
            "cpu_s": time.process_time() - started}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.steps.build", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--family", choices=(FAMILY, TEST_FAMILY), default=FAMILY)
    parser.add_argument("--variant", choices=VARIANTS, default="familiar")
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-episodes", type=int, default=0)
    parser.add_argument("--no-frames", action="store_true")
    o = parser.parse_args(argv)
    if o.family == FAMILY and o.variant != "familiar":
        parser.error("training data has only the familiar variant")
    out = o.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "cards.json").write_text(json.dumps(CARDS, indent=1, sort_keys=True))
    done = set()
    for path in out.glob("shards/*/records.jsonl"):
        for line in path.read_text().splitlines():
            done.add(json.loads(line)["episode_id"])
    epsilon = o.epsilon if o.family == FAMILY else 0.15
    jobs = [(i, o.family, o.variant, epsilon, not o.no_frames)
            for i in range(o.start, o.start + o.episodes)
            if f"{o.family}-{o.variant}-{i}" not in done]
    counts: Counter[str] = Counter()
    pending: list[dict[str, Any]] = []
    shard = len(list(out.glob("shards/*")))
    started = time.monotonic()
    partial = (out / "records.partial.jsonl").open("a")
    summaries = (out / "episodes.jsonl").open("a")
    with multiprocessing.get_context("spawn").Pool(o.workers, maxtasksperchild=50) as pool:
        for n, result in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            if result.get("dropped"):
                counts["dropped"] += 1
                continue
            for path, data in result["images"].items():
                (out / path).write_bytes(data)
            for record in result["records"]:
                partial.write(json.dumps(record, sort_keys=True) + "\n")
            summaries.write(json.dumps(result["summary"]) + "\n")
            counts["episodes"] += 1
            counts["decisions"] += len(result["records"])
            counts[f"teacher_success={result['summary']['success']}"] += 1
            pending.extend(result["records"])
            if o.shard_episodes and counts["episodes"] % o.shard_episodes == 0:
                write_shard(out, shard, pending)
                shard += 1
                pending = []
            if n % 25 == 0:
                rate = counts["decisions"] / max(time.monotonic() - started, 1e-9)
                print(f"{n}/{len(jobs)} episodes, {counts['decisions']} decisions, "
                      f"{rate:.1f}/s, {dict(counts)}", flush=True)
    if o.shard_episodes and pending:
        write_shard(out, shard, pending)
    partial.close()
    summaries.close()
    stats = {"generator": GENERATOR, "label_version": LABEL_VERSION, "family": o.family,
             "variant": o.variant, "uzumaki_commit": UZUMAKI_COMMIT,
             "seconds": round(time.monotonic() - started, 1), **counts}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
