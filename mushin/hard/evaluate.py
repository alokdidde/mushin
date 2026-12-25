"""Score a Mushin model and the rule selector on the hard scenes (``mushin.hard.build``).

    python -m mushin.hard.evaluate --scenes DIR --model alokdidde/mushin-0.8b-v0.1 --out OUT
        [--history 0,4] [--device cpu] [--no-decisions]

Two views of the same scenes:

- **Closed loop.** Each kept scene is run start to finish by the rule selector, by an informed
  rule selector (the rule with the true box size and a place approach that works, i.e. what is
  achievable) and by ``MushinPlanner`` once per ``--history`` setting (earlier steps shown to the
  model). uzumaki's evaluator decides success.
- **Decision level.** At every labelled decision of the scene's path, Mushin decides from the
  saved frames (no earlier steps), and its decision is tried under the label's own perturbations.
  Regret is the best option's expected utility minus that of the decision taken; the rule
  selector's regret comes from the label (``scored.rule``).

Writes ``episodes.jsonl``, ``decisions.jsonl`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from mushin.data import bodies as B


class SavedFrames:
    """Frames source that hands the planner the frames saved for one decision."""

    def __init__(self, root: Path) -> None:
        self.root, self.paths = root, {}

    def render(self) -> dict[str, bytes | None]:
        return {view: (self.root / path).read_bytes() for view, path in self.paths.items()}


class SharedFirst:
    """A ``MushinPlanner`` whose first decision is shared between ``--history`` settings: before
    any step is taken they see the same request, frames and (empty) history."""

    def __init__(self, planner: Any, cache: dict[str, Any]) -> None:
        self.planner, self.cache, self.started = planner, cache, False

    def note_results(self, results: list[dict[str, Any]]) -> None:
        self.planner.note_results(results)

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        first, self.started = not self.started, True
        if first and self.cache.get("request") == request:
            self.planner.history = copy.deepcopy(self.cache["history"])
            return copy.deepcopy(self.cache["decision"])
        decision = self.planner.decide(decision_id, role, request)
        if first:
            self.cache.update(copy.deepcopy({"request": request, "decision": decision,
                                             "history": self.planner.history}))
        return decision


def primary(run: Any) -> str | None:
    return (run.verdict or {}).get("primary")


def decisions_of(run: Any) -> list[dict[str, Any]]:
    return [e["data"]["output"] for e in run.bundle.get("events") or [] if e["kind"] == "decision"]


def summarize(episodes: list[dict[str, Any]], decisions: list[dict[str, Any]],
              planners: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"scenes": len(episodes)}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in episodes:
        groups["all"].append(e)
        groups[f"family:{e['family']}"].append(e)
        groups[f"body:{e['body']}"].append(e)
        groups[f"kind:{e['useful']}"].append(e)
    out["success"] = {
        name: {"n": len(rows), **{p: round(statistics.fmean(r[p]["success"] for r in rows), 3)
                                  for p in planners}}
        for name, rows in sorted(groups.items())
    }
    out["decisions_per_episode"] = {p: round(statistics.fmean(r[p]["decisions"]
                                                              for r in episodes), 2)
                                    for p in planners}
    out["abstained_episodes"] = {p: sum(r[p]["abstains"] > 0 for r in episodes)
                                 for p in planners}
    for p in planners:
        if p == "rule":
            continue
        out[f"paired_rule_vs_{p}"] = {
            f"{p}_only": sum(r[p]["success"] and not r["rule"]["success"] for r in episodes),
            "rule_only": sum(r["rule"]["success"] and not r[p]["success"] for r in episodes),
            "both": sum(r["rule"]["success"] and r[p]["success"] for r in episodes),
            "neither": sum(not r["rule"]["success"] and not r[p]["success"] for r in episodes),
        }
    # On abstain scenes nothing can succeed: stopping early (fewer wasted actions) is the goal.
    stop = [r for r in episodes if r["useful"] == "abstain"]
    if stop:
        out["abstain_scenes"] = {p: {"abstained": sum(r[p]["abstains"] > 0 for r in stop),
                                     "decisions_mean": round(statistics.fmean(
                                         r[p]["decisions"] for r in stop), 2)}
                                 for p in planners}
    if decisions:
        by: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in decisions:
            by["all"].append(d)
            by[f"family:{d['family']}"].append(d)
        out["decision_regret"] = {
            name: {
                "n": len(rows),
                "rule_mean": round(statistics.fmean(d["rule_regret"] for d in rows), 3),
                "mushin_mean": round(statistics.fmean(d["mushin_regret"] for d in rows), 3),
                "rule_bad_share": round(sum(d["rule_regret"] >= 0.3 for d in rows) / len(rows), 3),
                "mushin_bad_share": round(sum(d["mushin_regret"] >= 0.3 for d in rows)
                                          / len(rows), 3),
                "mushin_picks_best_skill": round(sum(d["mushin_option"] in d["near_best"]
                                                     for d in rows) / len(rows), 3),
            }
            for name, rows in sorted(by.items())
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.hard.evaluate", description=__doc__)
    parser.add_argument("--scenes", type=Path, required=True, help="mushin.hard.build output")
    parser.add_argument("--model", default="alokdidde/mushin-0.8b-v0.1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", default="0,4")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-decisions", action="store_true")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th scene from the i-th; "
                        "give each shard its own --out")
    parser.add_argument("--summarize", type=Path, nargs="*",
                        help="only merge these shard outputs into --out")
    parser.add_argument("--uzumaki", type=Path, default=None)
    options = parser.parse_args(argv)
    histories = [int(h) for h in options.history.split(",") if h != ""]
    planners = ["rule", "informed", *[f"mushin_h{h}" for h in histories]]
    if options.summarize:
        options.out.mkdir(parents=True, exist_ok=True)
        merged = {}
        for name in ("episodes.jsonl", "decisions.jsonl"):
            text = "".join((d / name).read_text() for d in options.summarize
                           if (d / name).exists())
            (options.out / name).write_text(text)
            merged[name] = [json.loads(line) for line in text.splitlines()]
        summary = summarize(merged["episodes.jsonl"], merged["decisions.jsonl"], planners)
        (options.out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
        return 0
    root = str(B.use_uzumaki(options.uzumaki))
    import torch
    from uzumaki.baseline import BASELINE_BUDGETS, RULE_SELECTORS
    from uzumaki.sim.run import run_sim_case

    from mushin.data.explore import Explorer, as_choice
    from mushin.data.render import Frames
    from mushin.eval.closed_loop import feed_tool_results
    from mushin.hard.build import EPSILON, make_scene
    from mushin.hard.labeller import InformedRule, score
    from mushin.hard.scenario import Scenario, scenario
    from mushin.train.checkpoint import load_pretrained
    from mushin.uzumaki_adapter import MushinPlanner

    if options.threads:
        torch.set_num_threads(options.threads)
    device = options.device or ("cuda" if torch.cuda.is_available() else "cpu")
    feed_tool_results()
    model = load_pretrained(options.model, device)
    scenes = [json.loads(line) for line in (options.scenes / "scenes.jsonl").read_text()
              .splitlines()]
    shard, shards = (int(x) for x in options.shard.split("/"))
    scenes = scenes[shard::shards]
    options.out.mkdir(parents=True, exist_ok=True)
    ep_log, dec_log = options.out / "episodes.jsonl", options.out / "decisions.jsonl"
    episodes = [json.loads(x) for x in ep_log.read_text().splitlines()] if ep_log.exists() else []
    decisions = [json.loads(x) for x in dec_log.read_text().splitlines()] \
        if dec_log.exists() else []
    done = {e["seed"] for e in episodes}
    started = time.monotonic()
    for n, scene in enumerate(scenes, 1):
        if scene["seed"] in done:
            continue
        body = B.BODIES[scene["body"]]
        rig = body.rig()
        case, spec = make_scene(body, scene["seed"])
        assert spec["family"] == scene["family"], scene["seed"]
        snapshot = B.snapshot(body.name, root)
        rule_factory = RULE_SELECTORS[body.protocol][1]

        def current(spec: dict[str, Any] = spec) -> Scenario:
            return Scenario(reported_size_m=spec["reported_size_m"],
                            failing_approaches=tuple(spec["failing_approaches"]))

        def runner(case: Any, selector: Any, frame_hook: Any = None) -> tuple[Any, Any]:
            return run_sim_case(case, snapshot, frame_hook=frame_hook, selector=selector,  # noqa: B023
                                planner_id="mushin-hard-eval", budgets=BASELINE_BUDGETS,
                                rig=rig, protocol=body.protocol)  # noqa: B023

        row: dict[str, Any] = {"seed": scene["seed"], "body": body.name,
                               "family": scene["family"], "useful": scene["useful"]}
        shared: dict[str, Any] = {}
        for name in planners:
            frames = None
            timings: list[float] = []
            with scenario(current()) as s:
                if name == "rule":
                    selector: Any = rule_factory()
                elif name == "informed":
                    selector = InformedRule(rule_factory(), case, s)
                else:
                    frames = Frames(rig.camera, body.wrist_camera, getattr(rig, "site", None),
                                    None)
                    selector = SharedFirst(MushinPlanner(
                        model, snapshot, B.task_card(body), body.protocol,
                        B.executable_skills(), frames, 0.0,
                        int(name.removeprefix("mushin_h"))), shared)
                t0 = time.monotonic()
                run, world = runner(case, selector, frames)
                timings.append(time.monotonic() - t0)
            if frames is not None:
                frames.close()
            outputs = decisions_of(run)
            row[name] = {"primary": primary(run), "success": primary(run) == "completed",
                         "decisions": len(outputs),
                         "abstains": sum(o.get("action") == "abstain" for o in outputs),
                         "choices": [as_choice(o) for o in outputs],
                         "xy_error_m": world.final_state()["xy_error_m"],
                         "wall_s": round(timings[0], 1)}
        episodes.append(row)
        with ep_log.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if not options.no_decisions:
            # Rebuild the scene's labelled path (the explorer's choices come from the seed).
            inputs = {sk.skill_id: sk.inputs for sk in snapshot.eligible(body.protocol)}
            explorer = Explorer(rule_factory(), inputs, B.executable_skills(), EPSILON,
                                random.Random(scene["seed"] + ":explore"), None)
            with scenario(current()):
                runner(case, explorer)
            saved = SavedFrames(options.scenes)
            for logged in scene["decisions"]:
                at = logged["step"]
                step = explorer.steps[at]
                if as_choice(step.decision)["option_id"] != logged["taken"]["option_id"]:
                    continue  # path not reproduced; skip rather than score the wrong state
                saved.paths = logged["frames"]
                planner = MushinPlanner(model, snapshot, B.task_card(body), body.protocol,
                                        B.executable_skills(), saved, 0.0, 0)
                decision = planner.decide(step.decision_id, "planner", step.request)
                result = score(runner, case, spec, explorer.steps, at, decision,
                               logged["labels"], rule_factory)
                choice = as_choice(decision)
                record = {"seed": scene["seed"], "family": scene["family"], "step": at,
                          "mushin_option": choice["option_id"],
                          "mushin_parameters": choice["parameters"],
                          "mushin_confidence": decision.get("mushin", {}).get("confidence"),
                          "mushin_regret": result["regret"],
                          "mushin_rate": result.get("rate"),
                          "rule_option": logged["teacher"]["option_id"],
                          "rule_parameters": logged["teacher"]["parameters"],
                          "rule_regret": logged["labels"]["scored"]["rule"]["regret"],
                          "best": logged["labels"]["best"],
                          "near_best": logged["labels"]["near_best"]}
                decisions.append(record)
                with dec_log.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
        print(f"{n}/{len(scenes)} {scene['seed']} {scene['family']} "
              + " ".join(f"{p}={row[p]['primary']}" for p in planners)
              + f"  wall {time.monotonic() - started:.0f}s", flush=True)
        (options.out / "summary.json").write_text(json.dumps(
            summarize(episodes, decisions, planners), indent=1))
    summary = summarize(episodes, decisions, planners)
    (options.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["success"]["all"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
