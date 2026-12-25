"""Build the hard closed-loop test: scenes where the skill choice decides the outcome.

    python -m mushin.hard.build --out DIR --scenes N [--bodies so101,panda,spot,g1,go1]
        [--workers 4] [--start 0] [--epsilon 0.3] [--abstain-share 0.2] [--no-frames]

Each candidate scene gets a fresh seed ``mushin-train-hardtest-<body>-<index>`` and one fault
family (``FAMILIES``). An exploration episode (the rule selector, epsilon-random) is run on it with
camera frames, and every decision on its path is labelled with ``mushin.hard.labeller`` (cf-v2).
A scene is kept when some decision has a spread of at least ``--min-spread`` in expected utility
between its best and worst option, i.e. when choosing matters. Scenes where no skill works at any
decision (abstaining is right) are kept up to ``--abstain-share`` of the kept set.

The family seeds must never be used for training: ``mushin.data.generate`` refuses the
``hardtest`` family. Writes ``candidates.jsonl`` (every candidate, as it finishes),
``scenes.jsonl`` (kept), ``images/`` and ``stats.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from mushin.data import bodies as B

FAMILY = "hardtest"
ARM_BODIES = ("so101", "panda", "spot", "g1", "go1")
#: Fault family -> sampling weight.
FAMILIES = {
    "size_low": 0.30,         # reported box size too small: the rule's grasp height misses
    "size_high": 0.08,        # reported too large (control: usually still works)
    "place_blocked": 0.22,    # the vertical place approach always fails; angled works
    "size_low+place_blocked": 0.10,
    "stuck_box": 0.10,        # every pick misses: stopping early is right
    "transient_twice": 0.12,  # two misses, then the pick works: retrying is right
    "unreachable": 0.08,      # the target is out of reach: abstaining is right
}


def scene_seed(body: str, index: int) -> str:
    return f"{B.TRAIN_SEED_PREFIX}{FAMILY}-{body}-{index:06d}"


def make_scene(body: B.Body, seed: str) -> tuple[Any, dict[str, Any]]:
    """The case and the scenario spec of one hard scene (deterministic in ``seed``)."""
    rng = random.Random(seed + ":hard")
    family = rng.choices(list(FAMILIES), weights=list(FAMILIES.values()))[0]
    case, _ = B.sample_case(body, seed, random.Random(seed))
    geometry = body.geometry(seed)
    case = dataclasses.replace(case, target_xy_m=tuple(geometry["target_xy_m"]),
                               misgrasp_picks=0, stale_observes=(), crash_on_call=None,
                               withdraw_goal_after_call=None)
    spec: dict[str, Any] = {"family": family, "reported_size_m": None, "failing_approaches": []}
    if family.startswith("size_low"):
        spec["reported_size_m"] = round(case.box_size_m * rng.uniform(0.4, 0.75), 4)
    if family == "size_high":
        spec["reported_size_m"] = round(case.box_size_m * rng.uniform(1.25, 1.6), 4)
    if family.endswith("place_blocked"):
        spec["failing_approaches"] = ["vertical"]
    if family == "stuck_box":
        case = dataclasses.replace(case, misgrasp_picks=1000)
    if family == "transient_twice":
        case = dataclasses.replace(case, misgrasp_picks=2)
    if family == "unreachable":
        from uzumaki.sim.cases import BASE_XY

        target = tuple(round(b + 3.0 * (t - b), 6)
                       for t, b in zip(case.target_xy_m, BASE_XY, strict=True))
        case = dataclasses.replace(case, target_xy_m=target)
    spec["case"] = {"box_size_m": case.box_size_m, "initial_xy_m": list(case.initial_xy_m),
                    "initial_yaw_deg": case.initial_yaw_deg,
                    "target_xy_m": list(case.target_xy_m), "misgrasp_picks": case.misgrasp_picks}
    return case, spec


def build_scene(job: tuple[str, int, float, str, bool, str]) -> dict[str, Any]:
    body_name, index, epsilon, out, frames_on, root = job
    B.use_uzumaki(Path(root))
    from uzumaki.baseline import BASELINE_BUDGETS, RULE_SELECTORS
    from uzumaki.sim.run import run_sim_case

    from mushin.data.explore import Explorer, as_choice, offered
    from mushin.hard.labeller import label_decision
    from mushin.hard.scenario import Scenario, scenario
    from mushin.schema import ABSTAIN, option_id

    body = B.BODIES[body_name]
    rig = body.rig()
    seed = scene_seed(body_name, index)
    case, spec = make_scene(body, seed)
    snapshot = B.snapshot(body_name, root)
    inputs = {s.skill_id: s.inputs for s in snapshot.eligible(body.protocol)}
    executable = B.executable_skills()
    rule_factory = RULE_SELECTORS[body.protocol][1]

    def runner(case: Any, selector: Any, frame_hook: Any = None) -> tuple[Any, Any]:
        return run_sim_case(case, snapshot, frame_hook=frame_hook, selector=selector,
                            planner_id="mushin-hard", budgets=BASELINE_BUDGETS, rig=rig,
                            protocol=body.protocol)

    started = time.monotonic()
    frames = None
    if frames_on:
        from mushin.data.render import Frames

        frames = Frames(rig.camera, body.wrist_camera, getattr(rig, "site", None),
                        random.Random(seed + ":render"))
    explorer = Explorer(rule_factory(), inputs, executable, epsilon,
                        random.Random(seed + ":explore"), frames)
    current = Scenario(reported_size_m=spec["reported_size_m"],
                       failing_approaches=tuple(spec["failing_approaches"]))
    with scenario(current):
        run, _ = runner(case, explorer, frames)
    if frames is not None:
        frames.close()
    rule_run = None
    with scenario(Scenario(reported_size_m=spec["reported_size_m"],
                           failing_approaches=tuple(spec["failing_approaches"]))):
        rule_run, _ = runner(case, rule_factory())
    rng = random.Random(seed + ":label")
    decisions, images = [], {}
    episode_id = seed.removeprefix(B.TRAIN_SEED_PREFIX)
    for at, step in enumerate(explorer.steps):
        label = label_decision(runner, case, spec, explorer.steps, at, executable, inputs,
                               rule_factory, rng, extra={"rule": step.teacher})
        paths = {}
        for view, data in (step.frames or {}).items():
            if data is not None:
                paths[view] = f"images/{episode_id}-{at}-{view}.jpg"
                images[paths[view]] = data
        entries = offered(step.request, executable)
        decisions.append({
            "step": at,
            "observation": {k: step.request["observation"].get(k)
                            for k in ("observation_id", *B.task_card(body).observation_fields)},
            "options": [option_id(e["skill_id"], e["skill_version"]) for e in entries]
            + [ABSTAIN],
            "teacher": as_choice(step.teacher),
            "taken": dict(as_choice(step.decision), source=step.source),
            "frames": paths,
            "labels": label,
        })
    for path, data in images.items():
        (Path(out) / path).write_bytes(data)
    verdict = (run.verdict or {}).get("primary")
    return {
        "seed": seed, "episode_id": episode_id, "body": body_name, "protocol": body.protocol,
        "family": spec["family"], "spec": spec,
        "explore_primary": verdict,
        "rule_primary": (rule_run.verdict or {}).get("primary"),
        "decisions": decisions,
        "rollouts": sum(d["labels"]["rollouts"] for d in decisions),
        "cpu_s": round(time.monotonic() - started, 1),
    }


def useful(scene: dict[str, Any], min_spread: float) -> str | None:
    """``choice`` when choosing matters somewhere on the scene's path: the rule selector's own
    decision (its skill and parameters) has a regret of at least ``min_spread``, two skill
    options differ that much in expected utility, or one enum value works where another fails.
    ``abstain`` when no skill works at any decision; ``None`` when every choice is about as good.
    """
    labels = [d["labels"] for d in scene["decisions"]]
    skill_eu = [[v for o, v in lab["expected_utility"].items() if o != "abstain"]
                for lab in labels]
    if all(not eu or max(eu) <= 0.0 for eu in skill_eu):
        return "abstain"
    if scene["rule_primary"] != "completed" and max(skill_eu[0], default=0.0) >= min_spread:
        return "choice"  # the rule selector fails a scene that a better first choice solves
    if any(lab["scored"]["rule"]["regret"] >= min_spread for lab in labels):
        return "choice"
    if any(len(eu) > 1 and max(eu) - min(eu) >= min_spread for eu in skill_eu):
        return "choice"
    if any(max(r.values()) - min(r.values()) >= 0.5 for lab in labels
           for o in lab["options"].values() for r in (o.get("enum_rates") or {}).values()):
        return "choice"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.hard.build", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", type=int, required=True, help="candidate scenes")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--bodies", default=",".join(ARM_BODIES))
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--min-spread", type=float, default=0.4)
    parser.add_argument("--abstain-share", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count()))
    parser.add_argument("--no-frames", action="store_true")
    parser.add_argument("--uzumaki", type=Path, default=None)
    options = parser.parse_args(argv)
    root = str(B.use_uzumaki(options.uzumaki))
    names = [n for n in options.bodies.split(",") if n]
    if set(names) - set(ARM_BODIES):
        parser.error(f"hard scenes cover the pick-place arms only: {ARM_BODIES}")
    out: Path = options.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    log = out / "candidates.jsonl"
    done = {json.loads(line)["seed"] for line in log.read_text().splitlines()} \
        if log.exists() else set()
    jobs = [(names[i % len(names)], i, options.epsilon, str(out), not options.no_frames, root)
            for i in range(options.start, options.start + options.scenes)
            if scene_seed(names[i % len(names)], i) not in done]
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(options.workers, maxtasksperchild=10) as pool, log.open("a") as handle:
        for n, scene in enumerate(pool.imap_unordered(build_scene, jobs), 1):
            handle.write(json.dumps(scene) + "\n")
            handle.flush()
            print(f"{n}/{len(jobs)} {scene['seed']} {scene['family']} rule={scene['rule_primary']}"
                  f" decisions={len(scene['decisions'])} rollouts={scene['rollouts']}"
                  f" {scene['cpu_s']}s  wall {time.monotonic() - started:.0f}s", flush=True)
    scenes = [json.loads(line) for line in log.read_text().splitlines()]
    for scene in scenes:
        scene["useful"] = useful(scene, options.min_spread)
    choice = [s for s in scenes if s["useful"] == "choice"]
    abstain = [s for s in scenes if s["useful"] == "abstain"]
    cap = int(options.abstain_share * len(choice) / max(1e-9, 1 - options.abstain_share))
    kept = sorted(choice + abstain[:cap], key=lambda s: s["seed"])
    with (out / "scenes.jsonl").open("w") as handle:
        for scene in kept:
            handle.write(json.dumps(scene) + "\n")
    decisions = [d for s in kept for d in s["decisions"]]
    stats = {
        "candidates": len(scenes),
        "kept": len(kept),
        "kept_choice": len(choice),
        "kept_abstain": min(len(abstain), cap),
        "dropped_easy": sum(s["useful"] is None for s in scenes),
        "kept_by_family": dict(Counter(s["family"] for s in kept)),
        "kept_by_body": dict(Counter(s["body"] for s in kept)),
        "candidates_by_family": dict(Counter(s["family"] for s in scenes)),
        "rule_primary_kept": dict(Counter(str(s["rule_primary"]) for s in kept)),
        "decisions_kept": len(decisions),
        "rollouts": sum(s["rollouts"] for s in scenes),
        "cpu_s": round(sum(s["cpu_s"] for s in scenes), 1),
        "cpu_s_per_rollout": round(sum(s["cpu_s"] for s in scenes)
                                   / max(1, sum(s["rollouts"] for s in scenes)), 3),
        "unreproduced": sum(not o["reproduced"] for s in scenes for d in s["decisions"]
                            for o in d["labels"]["options"].values()),
        "wall_s": round(time.monotonic() - started, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
