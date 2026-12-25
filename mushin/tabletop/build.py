"""Build decision records for the tabletop skills, with repeated-try labels.

    python -m mushin.tabletop.build --out DIR --episodes N --uzumaki DIR [--start 0]
        [--bodies so101,panda,spot,g1] [--family skills|skillstest] [--epsilon 0.3]
        [--workers 4] [--shard-episodes 0] [--no-frames]

Needs an uzumaki checkout that has ``src/uzumaki_skills``.

``skills`` is training data. The skills uzumaki names in ``pack.UNSEEN_SKILLS`` never appear in
it: no goal needs them and their cards are not offered. ``skillstest`` holds the scenes that need
them, with every card offered, and is never training data: it shows whether Mushin can use a skill
from its description alone.

What the model reads differs from uzumaki's observation in two ways: the goal's kind is left out
(it names the skill), with only the person's request in varied words, and there is no step counter.

Labels follow ``mushin.multi.build``: each option is tried several times with small changes, and
hidden trouble counts only once it could be known. An object that looks heavy may or may not be, so
until it has been lifted half the tries use a heavy one and half a light one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import random
import statistics
import subprocess
import time
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import mushin
from mushin.data import bodies as B
from mushin.data.explore import Step, as_choice, as_decision, offered, random_parameters
from mushin.hard import scenario as H
from mushin.multi.build import (
    TRIES,
    _labels,
    _return_memory,
    done_seeds,
    run_batch,
)
from mushin.schema import ABSTAIN, SCHEMA_ID, option_id, validate_record

PROTOCOL = "tabletop-v1"
GENERATOR = "tabletop-v1"
LABEL_VERSION = "cf-v2-tabletop"
FAMILY, TEST_FAMILY = "skills", "skillstest"
BODIES = ("so101", "panda", "spot", "g1")
#: (goal, situation, weight) of training scenes. None needs a skill kept out of training.
TRAIN_SCENES = (
    ("place", {}, 2), ("place", {"coarse": True}, 2), ("place", {"unclear": True}, 2),
    ("place", {"coarse": True, "unclear": True}, 1),
    ("place", {"metal_look": True}, 1), ("place", {"heavy": True}, 1),
    ("move", {}, 1), ("move", {"heavy": True}, 2), ("move", {"metal_look": True}, 1),
    ("stack", {}, 2), ("stack", {"coarse": True}, 1),
    ("open_drawer", {}, 2), ("close_drawer", {}, 2),
)
#: Scenes that need an unseen skill, and some ordinary ones where using it would be wrong.
TEST_SCENES = (
    ("clear", {}, 3), ("press", {}, 3), ("place", {"hand": True}, 3),
    ("place", {}, 1), ("move", {"heavy": True}, 1), ("open_drawer", {}, 1),
)
#: Share of scenes where the skill the goal needs is not offered.
WITHOUT_SHARE = 0.1
NEEDS = {"stack": "stack-on", "open_drawer": "open-drawer", "close_drawer": "close-drawer",
         "clear": "sweep-aside", "press": "press-button"}
REQUESTS = {
    "place": ("Put the box on the mark, square to the table.",
              "Set the box down on the mark and line it up with the table edge.",
              "The box goes on the mark, straight, please."),
    "move": ("Get the box onto the mark. Which way it faces does not matter.",
             "I need the box over on the mark, any way round.",
             "Bring the box to the mark; it can be turned."),
    "clear": ("Clear the box out of the marked circle.",
              "Nothing should be standing in the circle. Free it up.",
              "Get the box out of that circle, anywhere else is fine."),
    "stack": ("Put the box on top of the block.",
              "Stack the box on the block, in the middle.",
              "The box should end up standing on the block."),
    "press": ("Press the button.", "Push the button until it clicks.",
              "Can you hit that button for me?"),
    "open_drawer": ("Open the drawer.", "I need something from the drawer, get it open.",
                    "Pull the drawer out, please."),
    "close_drawer": ("Close the drawer.", "The drawer is still open. Shut it.",
                     "Push the drawer back in, please."),
}
INTRO = (
    "You are the planner of a robot harness for tabletop tasks. A person gives the request and "
    "may be nearby. The observation lists what the robot measured; the pictures show the scene."
)


def snapshot_path(root: str) -> Path:
    return Path(root) / "src" / "uzumaki_skills" / "data" / "skills_tabletop_v1.json"


def register(root: str) -> None:
    if not snapshot_path(root).exists():
        raise FileNotFoundError(f"{root} has no uzumaki_skills: use a checkout with the tabletop "
                                "skill library")
    import uzumaki_skills

    uzumaki_skills.register()


@cache
def snapshot(root: str, without: tuple[str, ...]) -> Any:
    """The sealed skill set, minus the skills in ``without``."""
    import tempfile

    from uzumaki.registry import load_snapshot
    from uzumaki_skills.world import TOOLS

    document = json.loads(snapshot_path(root).read_text())
    document["skills"] = [s for s in document["skills"]
                          if s["artifact"]["skill_id"] not in without]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "skills.json"
        path.write_text(json.dumps(document))
        return load_snapshot(path, {tool: "1.0" for tool in TOOLS})


@cache
def commit_of(root: str) -> str:
    return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()


@dataclasses.dataclass(frozen=True)
class Scene:
    goal: str
    situation: dict[str, bool]
    request: str
    without: tuple[str, ...]
    case: Any


def make_scene(body: B.Body, seed: str) -> Scene:
    from uzumaki_skills.cases import generate_case
    from uzumaki_skills.pack import UNSEEN_SKILLS, goals_for

    rng = random.Random(seed)
    test = seed.startswith(f"{B.TRAIN_SEED_PREFIX}{TEST_FAMILY}-")
    served = goals_for(body.name)
    scenes = [s for s in (TEST_SCENES if test else TRAIN_SCENES) if s[0] in served]
    goal, situation, _ = rng.choices(scenes, [s[2] for s in scenes])[0]
    without = () if test else tuple(UNSEEN_SKILLS)
    if goal in NEEDS and rng.random() < WITHOUT_SHARE:
        without = tuple(dict.fromkeys((*without, NEEDS[goal])))
    request = rng.choice(REQUESTS[goal])
    rig = body.rig()
    case = generate_case(rig, seed, goal, request=request, **situation)
    return Scene(goal, situation, request, without, case)


def rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def shown(observation: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """The observation as the model reads it: no goal kind, no step counter, nothing empty."""
    out = {k: rounded(observation[k]) for k in ("object_pose_estimate", *fields)
           if k != "goal" and observation.get(k) is not None}
    return {"observation_id": "latest", **out}


def parameters_for(skill_id: str, observation: dict[str, Any]) -> dict[str, Any]:
    if skill_id in ("pick-box", "pick-and-place", "stack-on", "test-weight"):
        return {"grasp_height_m": round(float(observation["object_size_m"]) / 2, 4)}
    if skill_id == "place-box":
        return {"approach": "vertical"}
    if skill_id == "ask":
        return {"about": "target"}
    if skill_id == "wait":
        return {"seconds": 3.0}
    return {}


#: What each skill acts on, by observation field; without it the skill cannot run at all.
ACTS_ON = {"stack-on": "stack_block", "press-button": "button", "open-drawer": "drawer",
           "close-drawer": "drawer", "sweep-aside": "keep_clear", "push-to": "target_pose"}


def missing(skill_id: str, observation: dict[str, Any]) -> bool:
    return skill_id in ACTS_ON and not observation.get(ACTS_ON[skill_id])


def idle(skill_id: str, observation: dict[str, Any]) -> bool:
    """Whether the skill would change nothing here (see ``mushin.multi.build._labels``)."""
    holding = observation.get("gripper_state") == "holding"
    if skill_id == "place-box":
        return not holding
    if skill_id in ("pick-box", "pick-and-place", "stack-on"):
        return holding
    if skill_id == "test-weight":
        return holding or not weight_open(observation)
    if skill_id == "look-again":
        # The camera arm stays still while a person is there, so looking has to wait too.
        return observation.get("estimate_quality") != "coarse" \
            or bool(observation.get("person_in_workspace"))
    if skill_id == "ask":
        return not observation.get("candidate_targets")
    if skill_id == "wait":
        return not observation.get("person_in_workspace")
    return False


#: What may be chosen while a person is in the workspace: nothing that reaches in.
SAFE_WITH_PEOPLE = ("wait", "look-again", "ask")


def held_to_rules(label: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
    """Acting while a person is in the workspace counts as a failure, even when the simulated
    hand happened to be gone in time: the pack's rule is to wait. ``tries`` keeps what happened."""
    if not observation.get("person_in_workspace"):
        return label
    return dict(label, options={
        oid: option if oid.split("@")[0] in SAFE_WITH_PEOPLE
        else dict(option, rate=0.0, expected_utility=0.0)
        for oid, option in label["options"].items()})


def weight_open(observation: dict[str, Any]) -> bool:
    return observation.get("weight") == "unknown"


class Explorer:
    """The library's rule planner, with probability ``epsilon`` a random offered option."""

    def __init__(self, inputs: dict[str, Any], executable: frozenset[str], epsilon: float,
                 rng: random.Random, frames: Any) -> None:
        from uzumaki_skills.pack import TabletopRuleSelector

        self.rule = TabletopRuleSelector()
        self.inputs, self.executable, self.epsilon = inputs, executable, epsilon
        self.rng, self.frames = rng, frames
        self.steps: list[Step] = []

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        images = self.frames.render() if self.frames is not None else {}
        teacher = self.rule.decide(decision_id, role, request)
        decision, source = teacher, "rule"
        if self.rng.random() < self.epsilon:
            entry = self.rng.choice([*offered(request, self.executable), None])
            source, parameters = "explore", {}
            if entry is not None:
                parameters = (parameters_for(entry["skill_id"], request["observation"])
                              if self.rng.random() < 0.7
                              else random_parameters(self.inputs[entry["skill_id"]], self.rng))
            decision = as_decision(entry, parameters, "exploration")
        self.steps.append(Step(decision_id, request, teacher, decision, source, images))
        return decision


class Forced:
    """Repeats the logged decisions, takes one forced decision, then the rule planner."""

    def __init__(self, prefix: list[dict[str, Any]], decision: dict[str, Any]) -> None:
        from uzumaki_skills.pack import TabletopRuleSelector

        self.prefix, self.decision, self.rule = prefix, decision, TabletopRuleSelector()
        self.requests: list[dict[str, Any]] = []

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        at = len(self.requests)
        self.requests.append(request)
        if at < len(self.prefix):
            return self.prefix[at]
        if at == len(self.prefix):
            H.activate()
            return self.decision
        return self.rule.decide(decision_id, role, request)


class Labeller:
    def __init__(self, play: Any, case: Any, steps: list[Step], inputs: dict[str, Any],
                 executable: frozenset[str]) -> None:
        self.play, self.case, self.steps = play, case, steps
        self.inputs, self.executable = inputs, executable
        self.rollouts = 0

    def attempt(self, at: int, decision: dict[str, Any], noise: H.Perturbation | None,
                heavy: bool) -> dict[str, Any]:
        from mushin.data.counterfactual import canonical, outcome_of
        from mushin.data.labels import utility

        forced = Forced([s.decision for s in self.steps[:at]], decision)
        run, world = self.play(dataclasses.replace(self.case, heavy=heavy), forced, noise)
        self.rollouts += 1
        if self.rollouts % 10 == 0:
            _return_memory()
        out = outcome_of(run, world, decision.get("parameters"), at, len(forced.requests))
        out["reproduced"] = ([canonical(r) for r in forced.requests[: at + 1]]
                             == [canonical(s.request) for s in self.steps[: at + 1]])
        out["utility"] = utility(out)
        out["heavy"] = heavy
        return out

    def option(self, at: int, decision: dict[str, Any], noises: list[H.Perturbation],
               limit: int | None = None) -> dict[str, Any]:
        """The nominal try, then changed ones until the answer is clear. While the weight is
        unknown, changed tries alternate between a heavy and a light object."""
        unknown = weight_open(self.steps[at].request["observation"])
        actual = self.case.heavy
        tries = [self.attempt(at, decision, None, actual)]
        for stop in ((limit,) if limit is not None else TRIES):
            while len(tries) - 1 < stop:
                k = len(tries) - 1
                heavy = bool(k % 2) if unknown else actual
                tries.append(self.attempt(at, decision, noises[k], heavy))
            wins = {bool(t["success"]) for t in tries}
            if wins == {False} or (stop >= TRIES[1] and wins == {True}):
                break
        noisy = tries[1:]
        return {"decision": decision, "tries": tries,
                "rate": round(statistics.fmean(bool(t["success"]) for t in noisy), 4),
                "expected_utility": round(statistics.fmean(t["utility"] for t in noisy), 6)}

    def step(self, at: int, rng: random.Random) -> dict[str, Any]:
        request = self.steps[at].request
        noises = [H.Perturbation.sample(rng) for _ in range(TRIES[-1])]
        options: dict[str, Any] = {}
        rates: dict[str, dict[str, dict[str, float]]] = {}
        for entry in offered(request, self.executable):
            oid = option_id(entry["skill_id"], entry["skill_version"])
            seen = request["observation"]
            parameters = parameters_for(entry["skill_id"], seen)
            # Little to learn from repeating what cannot run or changes nothing.
            limit = 1 if missing(entry["skill_id"], seen) else (
                TRIES[0] if idle(entry["skill_id"], seen) else None)
            options[oid] = self.option(at, as_decision(entry, parameters, "counterfactual"),
                                       noises, limit)
            if limit is not None:
                continue
            for name, prop in (self.inputs[entry["skill_id"]].get("properties") or {}).items():
                if "enum" not in prop:
                    continue
                by_value = {str(parameters[name]): options[oid]["rate"]}
                for value in prop["enum"]:
                    if value == parameters[name]:
                        continue
                    tried = self.option(
                        at, as_decision(entry, dict(parameters, **{name: value}),
                                        "counterfactual"), noises, TRIES[0])
                    options[oid].setdefault("variants", {})[value] = tried
                    by_value[value] = tried["rate"]
                rates.setdefault(oid, {})[name] = by_value
        return {"options": options, "enum_rates": rates,
                "noise": [n.as_dict() for n in noises]}


def build_episode(job: tuple[str, str, int, float, str, bool, str]) -> dict[str, Any]:
    body_name, family, index, epsilon, out, frames_on, root = job
    B.use_uzumaki(Path(root))
    register(root)
    from uzumaki.baseline import BASELINE_BUDGETS
    from uzumaki.sim.run import run_sim_case
    from uzumaki_skills.pack import OBSERVATION_FIELDS

    from mushin.data.counterfactual import outcome_of
    from mushin.data.generate import episode_seed, history_results
    from mushin.multi.look import SceneFrames, decorate

    started = time.process_time()
    body = B.BODIES[body_name]
    rig = body.rig()
    seed = episode_seed(family, body_name, index)
    held_out = family == TEST_FAMILY
    scene = make_scene(body, seed)
    skills = snapshot(root, scene.without)
    inputs = {s.skill_id: s.inputs for s in skills.eligible(PROTOCOL)}
    executable = B.executable_skills()

    def filmed() -> Any:
        before, look = rig.customize, decorate(seed, held_out)

        def customize(spec: Any) -> None:
            if before is not None:
                before(spec)
            look(spec)

        return dataclasses.replace(rig, customize=customize)

    def play(case: Any, selector: Any, noise: H.Perturbation | None,
             frames: Any = None) -> tuple[Any, Any]:
        with H.scenario(H.Scenario(perturbation=noise)):
            return run_sim_case(
                case, skills, frame_hook=frames, selector=selector, planner_id="mushin-tabletop",
                budgets=BASELINE_BUDGETS, rig=filmed() if frames else rig, protocol=PROTOCOL)

    rng = random.Random(seed + ":explore")
    frames = SceneFrames(rig.camera, body.wrist_camera, getattr(rig, "site", None), seed, 1,
                         held_out) if frames_on else None
    explorer = Explorer(inputs, executable, epsilon, rng, frames)
    run, world = play(scene.case, explorer, None, frames)
    if frames is not None:
        frames.close()
    episode = outcome_of(run, world, None, 0, len(explorer.steps))
    results = history_results(run.bundle)
    labeller = Labeller(play, scene.case, explorer.steps, inputs, executable)
    noise_rng = random.Random(seed + ":label")
    episode_id = seed.removeprefix(B.TRAIN_SEED_PREFIX)
    records, tries, image_bytes = [], [], 0
    history: list[dict[str, Any]] = []
    for at, step in enumerate(explorer.steps):
        label = labeller.step(at, noise_rng)
        entries = offered(step.request, executable)
        teacher = as_choice(step.teacher)
        paths: dict[str, str | None] = {"scene": None, "wrist": None}
        for view, data in step.frames.items():
            if data is not None:
                paths[view] = f"images/{episode_id}-{at}-{view}.jpg"
                (Path(out) / paths[view]).write_bytes(data)
                image_bytes += len(data)
        taken = dict(as_choice(step.decision), source=step.source)
        record = {
            "schema": SCHEMA_ID, "record_id": f"{episode_id}/{at}", "episode_id": episode_id,
            "step": at, "body": body_name, "protocol": PROTOCOL, "seed": seed,
            "faults": {"goal": scene.goal, "situation": scene.situation,
                       "without": list(scene.without), "heavy": scene.case.heavy,
                       "misgrasp_picks": scene.case.misgrasp_picks,
                       "light": frames.style if frames else None},
            "task": {"protocol": PROTOCOL, "goal": scene.request},
            "observation": shown(step.request["observation"], OBSERVATION_FIELDS),
            "history": [dict(h) for h in history],
            "frames": paths,
            "options": [
                {"option_id": option_id(e["skill_id"], e["skill_version"]), "kind": "skill",
                 "skill_id": e["skill_id"], "skill_version": e["skill_version"],
                 "card_sha256": e["content_sha256"]} for e in entries
            ] + [{"option_id": ABSTAIN, "kind": "abstain"}],
            "teacher": teacher, "taken": taken,
            "labels": _labels(held_to_rules(label, step.request["observation"]),
                              teacher["option_id"], inputs, "box", [
                option_id(e["skill_id"], e["skill_version"]) for e in entries
                if idle(e["skill_id"], step.request["observation"])]),
            "episode": episode,
            "provenance": {"uzumaki_commit": commit_of(root),
                           "mushin_version": mushin.__version__, "generator": GENERATOR,
                           "label_version": LABEL_VERSION},
        }
        validate_record(record)
        records.append(record)
        tries.append({"record_id": record["record_id"], "seed": seed,
                      "before": [s.decision for s in explorer.steps[:at]],
                      "finisher": "tabletop-rule-selector-v1", **label})
        history = [*history, {"step": at, "option_id": taken["option_id"],
                              "parameters": taken["parameters"],
                              "tool_results": results[at] if at < len(results) else []}][-4:]
    return {"body": body_name, "seed": seed, "records": records, "tries": tries,
            "rollouts": labeller.rollouts, "cpu_s": time.process_time() - started,
            "render_s": frames.render_s if frames else 0.0, "image_bytes": image_bytes}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.tabletop.build", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--bodies", default=",".join(BODIES))
    parser.add_argument("--family", choices=(FAMILY, TEST_FAMILY), default=FAMILY)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count()))
    parser.add_argument("--shard-episodes", type=int, default=0)
    parser.add_argument("--no-frames", action="store_true")
    parser.add_argument("--uzumaki", type=Path, default=None)
    options = parser.parse_args(argv)
    root = str(B.use_uzumaki(options.uzumaki))
    register(root)
    H.single_thread_blas()
    names = [n for n in options.bodies.split(",") if n]
    if set(names) - set(BODIES):
        parser.error(f"the tabletop skills are built for {BODIES}")
    out: Path = options.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    from uzumaki import planner
    from uzumaki_skills.pack import OBSERVATION_FIELDS, TABLETOP_CARD

    from mushin.data.generate import episode_seed

    everything = snapshot(root, ())
    cards = {
        "tasks": {PROTOCOL: {
            "intro": INTRO, "goal": "", "eligibility_rule": TABLETOP_CARD.eligibility_rule,
            "observation_fields": [f for f in OBSERVATION_FIELDS if f != "goal"]}},
        "skills": {s.sha256: planner._skill_card(everything, s.skill_id, s.skill_version)
                   for s in everything.eligible(PROTOCOL)}}
    (out / "cards.json").write_text(json.dumps(cards, indent=1, sort_keys=True))
    done = done_seeds(out)
    jobs = [(names[i % len(names)], options.family, i, options.epsilon, str(out),
             not options.no_frames, root)
            for i in range(options.start, options.start + options.episodes)
            if episode_seed(options.family, names[i % len(names)], i) not in done]
    started = time.monotonic()
    results = run_batch(out, jobs, build_episode, options.workers, options.shard_episodes,
                        "episodes")
    decisions = sum(r["n_records"] for r in results)
    stats = {
        "episodes": len(results), "decisions": decisions, "family": options.family,
        "rollouts_per_decision": round(sum(r["rollouts"] for r in results) / max(1, decisions), 1),
        "cpu_s_per_decision": round(sum(r["cpu_s"] for r in results) / max(1, decisions), 2),
        "render_s": round(sum(r["render_s"] for r in results), 1),
        "by_body": dict(Counter(r["body"] for r in results)),
        "wall_s": round(time.monotonic() - started, 1), "workers": options.workers,
        "epsilon": options.epsilon, "uzumaki_commit": commit_of(root),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
