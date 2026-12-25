"""Build several-object decision records with repeated-try labels.

    python -m mushin.multi.build --out DIR --pairs N [--start 0] [--bodies so101,panda,...]
        [--family multi|multitest] [--epsilon 0.3] [--workers 4] [--shard-pairs 0]
        [--first-only] [--uzumaki DIR]

The Go1 is left out unless asked for: it is the body held out of training.

Each pair (see ``mushin.multi.scene``) gives two episodes with the same seed, so both twins land
in the same split. Writes:

- ``records.jsonl``: ``mushin.decision/1.0`` records, readable by the existing training code. The
  observation has no step counter and no object sizes; the hidden truth (colours, shapes, what is
  held, visible pixels) is under ``faults.scene`` and is never shown to the model;
- ``tries.jsonl``: every rollout behind each label, with its noise, result and final state, plus
  the decisions before it, so another planner can finish the same situation later;
- ``images/``, ``cards.json`` and ``stats.json``, and with ``--shard-pairs`` the ``shards/`` that
  ``scripts/pod_job.sh`` uploads as they finish. A rerun skips the pairs already done.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import gc
import json
import multiprocessing
import random
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mushin
from mushin.data import bodies as B
from mushin.data.explore import Step, as_choice, as_decision, offered, random_parameters
from mushin.data.finalize import write_shard
from mushin.data.labels import (
    ABSTAIN_UTILITY,
    SOFT_TEMPERATURE,
    STEP_COST,
    parameter_labels,
    utility,
)
from mushin.hard.scenario import Perturbation, activate, single_thread_blas
from mushin.multi import scene as S
from mushin.schema import ABSTAIN, SCHEMA_ID, option_id, validate_record

GENERATOR = "multi-v1"
LABEL_VERSION = "cf-v2.1-multi"
#: Perturbed tries per option: hopeless ones stop at the first number, clear ones at the second.
TRIES = (2, 4, 8)
WRONG_OBJECT_TRIES = 1
LAYOUT_ATTEMPTS = 8
HELD_OUT_BODY = "go1"


def _return_memory() -> None:
    """Free finished simulations and give their memory back. Each rollout leaves its MuJoCo model
    in a reference cycle, and glibc keeps the freed pages: together about 1 GB per worker."""
    gc.collect()
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def shown(request: dict[str, Any], uv: dict[str, list[float]]) -> dict[str, Any]:
    """The observation as the model reads it: no step counter, no size, positions to 1 mm."""
    o = request["observation"]
    target = o["target_pose"]
    return {
        "observation_id": "latest",
        "gripper_state": o["gripper_state"],
        "held_object": o["held_object"],
        "objects": {k: {"x_m": round(p["x_m"], 3), "y_m": round(p["y_m"], 3),
                        "image": uv.get(k)} for k, p in (o["objects"] or {}).items()},
        "target_pose": {k: round(target[k], 3) for k in ("x_m", "y_m", "yaw_deg")},
    }


@dataclasses.dataclass(frozen=True)
class Known:
    """What a careful observer could know at one decision. Labels must not punish a choice for
    trouble nobody could have noticed yet: a grip that will never hold, a blocked approach, an
    object that will be moved, a slippery one."""

    picks: int  # grip attempts so far
    place_failed: bool
    event_seen: bool
    touched: bool

    def misgrasps(self, actual: int) -> int:
        """Failed grips to simulate: after two, that the grip keeps failing is in the history."""
        return actual if self.picks >= 2 else min(actual, self.picks)

    def scene(self, scene: S.MultiScene) -> S.MultiScene:
        changes: dict[str, Any] = {}
        if not self.place_failed:
            changes["failing_approaches"] = ()
        if not self.event_seen:
            changes["disturbance"] = {"name": None}
        if not self.touched:
            changes["things"] = [dataclasses.replace(t, density=S.Thing.density, slip=1.0)
                                 for t in scene.things]
        return dataclasses.replace(scene, **changes)


NOTHING_KNOWN = Known(picks=0, place_failed=False, event_seen=False, touched=False)


class Explorer:
    """Follows the informed planner, with probability ``epsilon`` a random option instead. A
    twin may first repeat its partner's decisions, which are often wrong for it: that is how
    episodes come to hold the wrong object."""

    def __init__(self, scene: S.MultiScene, inputs: dict[str, Any], epsilon: float,
                 rng: random.Random, frames: Any, follow: list[dict[str, Any]]) -> None:
        self.scene, self.inputs, self.epsilon, self.rng = scene, inputs, epsilon, rng
        self.frames, self.follow = frames, follow
        self.informed = S.InformedMulti(scene)
        self.steps: list[Step] = []
        self.truth: list[dict[str, Any]] = []
        self.known: list[Known] = []
        self.place_failed = False

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        images = self.frames.render() if self.frames is not None else {}
        self.place_failed |= self.scene.world._last_result == "place_failed"
        self.informed.knows_blocked = self.place_failed
        teacher = self.informed.decide(decision_id, role, request)
        decision, source = teacher, "rule"
        entries = offered(request, S.EXECUTABLE)
        at = len(self.steps)
        followed = self.follow[at] if at < len(self.follow) else None
        if followed is not None:
            decision, source = followed, "explore"
        elif self.rng.random() < self.epsilon:
            entry = self.rng.choice([*entries, *entries, None])
            source, parameters = "explore", {}
            if entry is not None:
                parameters = random_parameters(self.inputs[entry["skill_id"]], self.rng)
                if self.rng.random() < 0.7 and "object" in parameters:
                    parameters = S.parameters_for(entry["skill_id"], self.scene,
                                                  parameters["object"])
            decision = as_decision(entry, parameters, "exploration")
        world, what = self.scene.world, self.scene.disturbance
        self.known.append(Known(
            picks=world.picks,
            place_failed=self.place_failed,
            event_seen=self.scene.seen >= what.get("at_observe", 0),
            touched=at > 0))
        self.truth.append({
            **(self.frames.truth if self.frames is not None else {}),
            "held": S.IDS[self.scene.active] if world.held else None,
            "named_object": self.scene.goal_id,
        })
        self.steps.append(Step(decision_id, request, teacher, decision, source, images))
        return decision


class Forced:
    """Repeats the logged decisions, takes one forced decision, then the informed planner."""

    def __init__(self, prefix: list[dict[str, Any]], decision: dict[str, Any],
                 scene: S.MultiScene) -> None:
        self.prefix, self.decision = prefix, decision
        self.scene, self.informed = scene, S.InformedMulti(scene)
        self.requests: list[dict[str, Any]] = []

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        at = len(self.requests)
        self.requests.append(request)
        if at < len(self.prefix):
            return self.prefix[at]
        if at == len(self.prefix):
            from mushin.hard import scenario as H

            activate()
            noise = H._CURRENT.perturbation if H._CURRENT is not None else None
            if noise is not None:
                model = self.scene.world.model
                for i, thing in enumerate(self.scene.things):
                    model.geom_friction[model.geom(S.body_name(i)).id][0] = (
                        thing.slip * noise.friction_scale)
            return self.decision
        return self.informed.decide(decision_id, role, request)


class Labeller:
    """Repeated tries from one decision of one episode."""

    def __init__(self, play: Any, scene: S.MultiScene, steps: list[Step],
                 inputs: dict[str, Any], known: list[Known]) -> None:
        self.play, self.scene, self.steps, self.inputs = play, scene, steps, inputs
        self.known = known
        self.rollouts = 0

    def attempt(self, at: int, decision: dict[str, Any], noise: Perturbation | None
                ) -> dict[str, Any]:
        from mushin.data.counterfactual import canonical, outcome_of

        scene = self.known[at].scene(self.scene).fresh()
        forced = Forced([s.decision for s in self.steps[:at]], decision, scene)
        run, world = self.play(scene, forced, noise, known=self.known[at])
        self.rollouts += 1
        if self.rollouts % 10 == 0:
            _return_memory()
        out = outcome_of(run, world, decision.get("parameters"), at, len(forced.requests))
        out["reproduced"] = ([canonical(r) for r in forced.requests[: at + 1]]
                             == [canonical(s.request) for s in self.steps[: at + 1]])
        out["utility"] = utility(out)
        out["contacts"] = [c["pair"] for c in run.audit.get("contacts", [])][:2]
        out["poses"] = {n: [round(v, 4) for v in S.box_pose(world, i)]
                        for i, n in enumerate(scene.ids)}
        return out

    def option(self, at: int, decision: dict[str, Any], noises: list[Perturbation],
               limit: int | None = None) -> dict[str, Any]:
        """The nominal try, then perturbed ones until the answer is clear."""
        tries = [self.attempt(at, decision, None)]
        for stop in ((limit,) if limit is not None else TRIES):
            while len(tries) - 1 < stop:
                tries.append(self.attempt(at, decision, noises[len(tries) - 1]))
            wins = {bool(t["success"]) for t in tries}
            if wins == {False} or (stop >= TRIES[1] and wins == {True}):
                break
        noisy = tries[1:]
        return {"decision": decision, "tries": tries,
                "rate": round(statistics.fmean(bool(t["success"]) for t in noisy), 4),
                "expected_utility": round(statistics.fmean(t["utility"] for t in noisy), 6)}

    def step(self, at: int, rng: random.Random, truth: dict[str, Any]) -> dict[str, Any]:
        request = self.steps[at].request
        scene = self.known[at].scene(self.scene)
        noises = [Perturbation.sample(rng) for _ in range(TRIES[-1])]
        goal = truth["named_object"]
        here = list(request["observation"]["objects"] or {})
        best_guess = goal or (here[0] if here else S.IDS[0])
        options: dict[str, Any] = {}
        rates: dict[str, dict[str, dict[str, float]]] = {}
        for entry in offered(request, S.EXECUTABLE):
            oid = option_id(entry["skill_id"], entry["skill_version"])
            parameters = S.parameters_for(entry["skill_id"], scene, best_guess)
            options[oid] = self.option(at, as_decision(entry, parameters, "counterfactual"), noises)
            for name, prop in self.inputs[entry["skill_id"]]["properties"].items():
                if "enum" not in prop:
                    continue
                by_value = {str(parameters[name]): options[oid]["rate"]}
                for value in prop["enum"]:
                    if value == parameters[name]:
                        continue
                    if name == "approach" and truth["held"] is None:
                        by_value[value] = options[oid]["rate"]  # rejected before any approach
                        continue
                    other = (S.parameters_for(entry["skill_id"], scene, value)
                             if name == "object" else dict(parameters, **{name: value}))
                    tried = self.option(at, as_decision(entry, other, "counterfactual"), noises,
                                        WRONG_OBJECT_TRIES if name == "object" else TRIES[0])
                    options[oid].setdefault("variants", {})[value] = tried
                    by_value[value] = tried["rate"]
                rates.setdefault(oid, {})[name] = by_value
        return {"options": options, "enum_rates": rates,
                "noise": [n.as_dict() for n in noises]}


def _labels(label: dict[str, Any], teacher: str, inputs: dict[str, Any],
            goal: str | None, pointless: Iterable[str] = ()) -> dict[str, Any]:
    """``pointless`` options change nothing here (placing with an empty hand). The planner that
    takes over recovers, so a few lucky tries can make one look best; doing nothing first can
    never beat acting now, so each is worth at most one step less than the best real option."""
    outcomes: dict[str, Any] = {}
    params: dict[str, Any] = {}
    values = {}
    for oid, option in label["options"].items():
        first = {k: v for k, v in option["tries"][0].items()
                 if k not in ("utility", "contacts", "poses")}
        outcomes[oid] = dict(first, success=option["rate"] >= 0.5)
        values[oid] = option["expected_utility"]
        schema = inputs[oid.split("@")[0]]
        chosen = dict(option["decision"]["parameters"])
        if goal is None:
            chosen.pop("object", None)  # no object is right, so there is nothing to teach
            chosen.pop("grasp_height_m", None)
        labelled = parameter_labels(schema, chosen, {
            name: [rate[str(v)] >= 0.5 for v in schema["properties"][name]["enum"]]
            for name, rate in label["enum_rates"].get(oid, {}).items()})
        if labelled:
            params[oid] = labelled
    outcomes[ABSTAIN] = {"success": None, "primary": "abstained"}
    values[ABSTAIN] = ABSTAIN_UTILITY
    idle = set(pointless)
    real = max(v for o, v in values.items() if o not in idle)
    values.update({o: round(min(v, real - STEP_COST), 6)
                   for o, v in values.items() if o in idle})
    # The v1 rule for ties and soft targets, on expected instead of single-try utilities.
    import math

    best = max(values.values())
    tied = [o for o, v in values.items() if v == best]
    hard = teacher if teacher in tied else tied[0]
    weights = {o: math.exp((v - best) / SOFT_TEMPERATURE) for o, v in values.items()}
    total = sum(weights.values())
    soft = {o: round(w / total, 6) for o, w in weights.items()}
    soft[hard] = round(soft[hard] + round(1.0 - sum(soft.values()), 6), 6)
    return {"option_outcomes": outcomes, "utility": values, "choice": hard, "choice_soft": soft,
            "params": params}


def pointless(truth: dict[str, Any]) -> tuple[str, ...]:
    """Options the arm rejects outright, given what it really holds."""
    if truth["held"] is None:
        return ("place-box@1",)
    return ("pick-object@1", "pick-and-place-object@1")


def workable(play: Any, scenes: list[S.MultiScene]) -> bool:
    """Whether the informed planner finishes both twins when nothing goes wrong."""
    for scene in scenes:
        if scene.goal is None:
            continue
        calm = NOTHING_KNOWN.scene(scene).fresh()
        run, _ = play(calm, S.InformedMulti(calm), None, known=NOTHING_KNOWN)
        if (run.verdict or {}).get("primary") != "completed":
            return False
    return True


#: A pair counts as readable when a person could tell the answer from the frames.
READABLE_RGB = 45.0
READABLE_PX = {"colour": 40, "absent": 40, "both": 120, "shape": 120, "size": 60}


def readable(scenes: list[S.MultiScene], truths: list[dict[str, Any]]) -> bool:
    """Whether the first frames show what tells the twins apart: the objects that changed are
    in view (in a frame that is not missing) and, for colours, look different enough."""
    changed = [i for i, (a, b) in enumerate(zip(scenes[0].things, scenes[1].things, strict=True))
               if a != b]
    kind = scenes[0].kind
    recoloured = [i for i in changed if scenes[0].things[i].colour != scenes[1].things[i].colour]
    for truth in truths:
        views = [v for v in truth["visible_px"].values()]
        if any(max(v[S.IDS[i]] for v in views) < READABLE_PX[kind] for i in changed):
            return False
    for i in recoloured:
        a, b = (t["seen_rgb"].get(S.IDS[i]) for t in truths)
        if a and b and sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) ** 0.5 < READABLE_RGB:
            return False
    return True


def build_pair(job: tuple[str, str, int, float, str, bool, str, bool]) -> dict[str, Any]:
    body_name, family, index, epsilon, out, frames_on, root, first_only = job
    B.use_uzumaki(Path(root))
    from uzumaki.baseline import BASELINE_BUDGETS
    from uzumaki.sim.run import run_sim_case

    from mushin.data.generate import episode_seed, history_results
    from mushin.multi.look import SceneFrames, decorate

    started = time.process_time()
    body = B.BODIES[body_name]
    rig = body.rig()
    seed = episode_seed(family, body_name, index)
    held_out = family == S.TEST_FAMILY
    current: dict[str, Any] = {}

    def play(scene: S.MultiScene, selector: Any, noise: Perturbation | None,
             frames: Any = None, known: Known | None = None) -> tuple[Any, Any]:
        case = S.case_for(current["case"], scene)
        if known is not None:
            case = dataclasses.replace(case, misgrasp_picks=known.misgrasps(case.misgrasp_picks))
        with S.playing(scene, noise):
            return run_sim_case(
                case, S.snapshot(len(scene.things), root, missing), frame_hook=frames,
                selector=selector, planner_id="mushin-multi", budgets=BASELINE_BUDGETS,
                rig=S.rig_with(rig, scene, decorate(seed, held_out) if frames else None),
                bodies=S.SKILL_BODIES)

    for attempt in range(LAYOUT_ATTEMPTS):
        current["case"], scenes, faults = S.make_pair(body, seed, attempt)
        missing = scenes[0].disturbance.get("skill")
        as_drawn = scenes[0].crowded or scenes[0].odd_size
        good = as_drawn or workable(play, scenes)
        if good:
            break
    layout_cpu = time.process_time() - started
    records, tries, images = [], [], {}
    result = {"body": body_name, "seed": seed, "records": records, "tries": tries,
              "rollouts": 0, "layout_cpu_s": layout_cpu, "render_s": 0.0, "image_bytes": 0,
              "attempts": attempt + 1, "dropped": None}
    if not good:
        # The arm hits something whatever is chosen, and nothing in the frames says so.
        return dict(result, dropped="no workable layout", cpu_s=time.process_time() - started)
    follow: list[dict[str, Any]] = []
    render_s = 0.0
    rollouts = 0
    played = []
    for scene in scenes:
        episode_id = f"{seed.removeprefix(B.TRAIN_SEED_PREFIX)}-t{scene.twin}"
        rng = random.Random(f"{seed}:explore:{scene.twin}")
        live = scene.fresh()
        frames = SceneFrames(rig.camera, body.wrist_camera, getattr(rig, "site", None), seed,
                             len(scene.things), held_out, scene.disturbance) if frames_on else None
        snapshot = S.snapshot(len(scene.things), root, scene.disturbance.get("skill"))
        inputs = {s.skill_id: s.inputs for s in snapshot.eligible("pick-place-v1")}
        # Half of the second twins start with their partner's first decision.
        copied = follow[:1] if scene.twin == 1 and rng.random() < 0.5 else []
        if frames is not None:
            frames.where = lambda i, live=live: S.settled_pose(live.world, live, i)[:2]
        explorer = Explorer(live, inputs, epsilon, rng, frames, copied)
        run, world = play(live, explorer, None, frames)
        if frames is not None:
            frames.close()
            render_s += frames.render_s
        follow = [s.decision for s in explorer.steps]
        played.append((scene, episode_id, frames, explorer, inputs, run, world))
    clear = not frames_on or readable(scenes, [p[3].truth[0] for p in played])
    if not clear:
        return dict(result, dropped="not readable", render_s=render_s,
                    cpu_s=time.process_time() - started)
    for scene, episode_id, frames, explorer, inputs, run, world in played:
        from mushin.data.counterfactual import outcome_of

        episode = outcome_of(run, world, None, 0, len(explorer.steps))
        results = history_results(run.bundle)
        labeller = Labeller(play, scene, explorer.steps, inputs, explorer.known)
        noise_rng = random.Random(seed + ":label")
        history: list[dict[str, Any]] = []
        for at, step in enumerate(explorer.steps[:1] if first_only else explorer.steps):
            truth = explorer.truth[at]
            label = labeller.step(at, noise_rng, truth)
            entries = offered(step.request, S.EXECUTABLE)
            teacher = as_choice(step.teacher)
            labels = _labels(label, teacher["option_id"], inputs, truth["named_object"],
                             pointless(truth))
            paths: dict[str, str | None] = {"scene": None, "wrist": None}
            for view, data in step.frames.items():
                if data is not None:
                    paths[view] = f"images/{episode_id}-{at}-{view}.jpg"
                    images[paths[view]] = data
            taken = dict(as_choice(step.decision), source=step.source)
            record = {
                "schema": SCHEMA_ID, "record_id": f"{episode_id}/{at}",
                "episode_id": episode_id, "step": at, "body": body_name,
                "protocol": S.PROTOCOL, "seed": seed,
                "faults": {**faults, "scene": scene.spec(), "truth": truth,
                           "light": frames.style if frames else None,
                           "layout_attempt": attempt, "readable": frames_on or None},
                "task": {"protocol": S.PROTOCOL, "goal": scene.goal_text},
                "observation": shown(step.request, truth.get("uv", {})),
                "history": [dict(h) for h in history],
                "frames": paths,
                "options": [
                    {"option_id": option_id(e["skill_id"], e["skill_version"]), "kind": "skill",
                     "skill_id": e["skill_id"], "skill_version": e["skill_version"],
                     "card_sha256": e["content_sha256"]} for e in entries
                ] + [{"option_id": ABSTAIN, "kind": "abstain"}],
                "teacher": teacher, "taken": taken, "labels": labels, "episode": episode,
                "provenance": {"uzumaki_commit": B.PINNED_COMMIT,
                               "mushin_version": mushin.__version__, "generator": GENERATOR,
                               "label_version": LABEL_VERSION},
            }
            validate_record(record)
            records.append(record)
            tries.append({"record_id": record["record_id"], "seed": seed,
                          "layout_attempt": attempt, "twin": scene.twin,
                          "before": [s.decision for s in explorer.steps[:at]],
                          "finisher": S.InformedMulti.name, **label})
            history.append({"step": at, "option_id": taken["option_id"],
                            "parameters": taken["parameters"],
                            "tool_results": results[at] if at < len(results) else []})
            history = history[-4:]
        rollouts += labeller.rollouts
    for path, data in images.items():
        (Path(out) / path).write_bytes(data)
    return dict(result, rollouts=rollouts, cpu_s=time.process_time() - started,
                render_s=render_s, image_bytes=sum(len(d) for d in images.values()))


def done_seeds(out: Path) -> set[str]:
    """Seeds whose records an earlier run already wrote (or uploaded as shards)."""
    done = set()
    for path in [out / "records.jsonl", *out.glob("shards/*/records.jsonl")]:
        if path.exists():
            done |= {json.loads(line)["seed"] for line in path.open()}
    return done


#: A worker the system kills (out of memory) takes its job with it, and the pool then waits for
#: that job forever. No single job takes this long, so after such a silence the rest are lost.
SILENCE_S = 900.0


def run_batch(out: Path, jobs: list[Any], build: Any, workers: int, shard_size: int,
              what: str, silence_s: float = SILENCE_S) -> list[dict[str, Any]]:
    """Run ``build`` on every job in fresh processes, appending ``records`` and ``tries`` as each
    finishes (and closing a shard every ``shard_size`` jobs); returns the rest of each result.
    Jobs whose worker died are left out; running again with the same ``out`` retries them."""
    started, results = time.monotonic(), []
    shard: dict[str, list[dict[str, Any]]] = {"records": [], "tries": []}
    shards = len(list(out.glob("shards/s*")))
    context = multiprocessing.get_context("spawn")
    # One job per process: memory grows over jobs, and killed workers were the cost of reusing them.
    with context.Pool(workers, maxtasksperchild=1) as pool, \
            (out / "records.jsonl").open("a") as records, (out / "tries.jsonl").open("a") as tries:
        finished = pool.imap_unordered(build, jobs)
        for n in range(1, len(jobs) + 1):
            try:
                result = finished.next(timeout=silence_s)
            except multiprocessing.TimeoutError:
                print(f"{len(jobs) - n + 1} {what} lost with their workers", flush=True)
                break
            for name, handle in (("records", records), ("tries", tries)):
                rows = result.pop(name)
                for row in rows:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                result[f"n_{name}"] = len(rows)
                shard[name] += rows
            results.append(result)
            if shard_size and n % shard_size == 0:
                write_shard(out, shards, shard["records"], shard["tries"])
                shards, shard = shards + 1, {"records": [], "tries": []}
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {what}, {time.monotonic() - started:.0f} s", flush=True)
        if shard_size and (shard["records"] or shard["tries"]):
            write_shard(out, shards, shard["records"], shard["tries"])
    return results


def card_set(root: str) -> dict[str, Any]:
    """Every task and skill card a record of this protocol can point to."""
    from uzumaki import planner

    card = planner.PICK_PLACE_CARD
    cards: dict[str, Any] = {"skills": {}, "tasks": {S.PROTOCOL: {
        "intro": S.INTRO, "goal": "", "eligibility_rule": card.eligibility_rule,
        "observation_fields": ["gripper_state", "held_object", "objects", "target_pose"]}}}
    offers = [(n, without) for n in range(2, len(S.IDS) + 1)
              for without in (None, "pick-object", "pick-and-place-object")]
    for count, without in offers:
        snapshot = S.snapshot(count, root, without)
        for skill in snapshot.eligible("pick-place-v1"):
            cards["skills"][skill.sha256] = planner._skill_card(snapshot, skill.skill_id,
                                                                skill.skill_version)
    return cards


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.multi.build", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--bodies", default=",".join(b for b in S.ARM_BODIES if b != HELD_OUT_BODY))
    parser.add_argument("--family", choices=(S.FAMILY, S.TEST_FAMILY), default=S.FAMILY)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count()))
    parser.add_argument("--first-only", action="store_true",
                        help="label only the first decision of each episode (test sets)")
    parser.add_argument("--shard-pairs", type=int, default=0,
                        help="also write shards/ of this many pairs each (0: off)")
    parser.add_argument("--no-frames", action="store_true")
    parser.add_argument("--uzumaki", type=Path, default=None)
    options = parser.parse_args(argv)
    root = str(B.use_uzumaki(options.uzumaki))
    single_thread_blas()
    names = [n for n in options.bodies.split(",") if n]
    if set(names) - set(S.ARM_BODIES):
        parser.error(f"several-object scenes cover the pick-place arms only: {S.ARM_BODIES}")
    out: Path = options.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    cards = card_set(root)
    (out / "cards.json").write_text(json.dumps(cards, indent=1, sort_keys=True))
    done = done_seeds(out)
    from mushin.data.generate import episode_seed

    jobs = [(names[i % len(names)], options.family, i, options.epsilon, str(out),
             not options.no_frames, root, options.first_only)
            for i in range(options.start, options.start + options.pairs)
            if episode_seed(options.family, names[i % len(names)], i) not in done]
    started = time.monotonic()
    results = run_batch(out, jobs, build_pair, options.workers, options.shard_pairs, "pairs")
    decisions = sum(r["n_records"] for r in results)
    stats = {
        "pairs": len(results), "decisions": decisions,
        "rollouts": sum(r["rollouts"] for r in results),
        "rollouts_per_decision": round(sum(r["rollouts"] for r in results) / max(1, decisions), 1),
        "cpu_s_per_decision": round(sum(r["cpu_s"] for r in results) / max(1, decisions), 2),
        "layout_cpu_s": round(sum(r["layout_cpu_s"] for r in results), 1),
        "render_s": round(sum(r["render_s"] for r in results), 1),
        "image_bytes": sum(r["image_bytes"] for r in results),
        "dropped": dict(Counter(r["dropped"] for r in results if r["dropped"])),
        "layout_attempts": dict(Counter(r["attempts"] for r in results)),
        "wall_s": round(time.monotonic() - started, 1), "workers": options.workers,
        "family": options.family, "epsilon": options.epsilon,
        "uzumaki_commit": B.PINNED_COMMIT,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
