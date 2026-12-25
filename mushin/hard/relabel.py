"""Relabel existing ``cf-v1`` decisions with ``cf-v2`` and compare the two labels.

    python -m mushin.hard.relabel --records shards/*/records.jsonl --out DIR [--per-body 125]
        [--workers 4] [--epsilon 0.3]

Records are sampled evenly per body (whole episodes are replayed once, so sampled decisions are
grouped by episode). Each episode is reproduced by running the exploration episode again on its
seed: the explorer's choices come from the seed alone, so no frames are needed, and the replayed
choices are checked against the logged ones. Every sampled decision is then labelled with
``mushin.hard.labeller`` (plain uzumaki, no hard-scene faults). Writes ``relabels.jsonl`` and
``summary.json``: how often the old hard label is among the new near-best options, how often it is
clearly worse (regret at least 0.3), how many decisions are near-ties, and the rollout cost.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mushin.data import bodies as B
from mushin.hard.scenario import single_thread_blas


def relabel_episode(job: tuple[str, list[dict[str, Any]], float, str]) -> list[dict[str, Any]]:
    body_name, records, epsilon, root = job
    B.use_uzumaki(Path(root))
    from uzumaki.baseline import BASELINE_BUDGETS, RULE_SELECTORS
    from uzumaki.sim.run import run_sim_case

    from mushin.data.explore import Explorer, as_choice
    from mushin.hard.labeller import label_decision

    body = B.BODIES[body_name]
    rig = body.rig()
    seed = records[0]["seed"]
    rng = random.Random(seed)
    case, _ = B.sample_case(body, seed, rng)
    snapshot = B.snapshot(body_name, root)
    inputs = {s.skill_id: s.inputs for s in snapshot.eligible(body.protocol)}
    executable = B.executable_skills()
    rule_factory = RULE_SELECTORS[body.protocol][1]

    def runner(case: Any, selector: Any) -> tuple[Any, Any]:
        return run_sim_case(case, snapshot, selector=selector, planner_id="mushin-explorer",
                            budgets=BASELINE_BUDGETS, rig=rig, protocol=body.protocol)

    started = time.monotonic()
    explorer = Explorer(rule_factory(), inputs, executable, epsilon, rng, None)
    runner(case, explorer)
    out = []
    for record in records:
        at = record["step"]
        reproduced = (at < len(explorer.steps)
                      and as_choice(explorer.steps[at].decision)["option_id"]
                      == record["taken"]["option_id"])
        row: dict[str, Any] = {"record_id": record["record_id"], "body": body_name,
                               "step": at, "reproduced": reproduced}
        if reproduced:
            t0 = time.monotonic()
            label = label_decision(runner, case, {}, explorer.steps, at, executable, inputs,
                                   rule_factory, random.Random(record["record_id"]),
                                   extra={"rule": explorer.steps[at].teacher})
            v1 = record["labels"]
            row.update({
                "v1_choice": v1["choice"],
                "v1_outcomes": {o: v.get("success") for o, v in v1["option_outcomes"].items()},
                "v2": label,
                "cpu_s": round(time.monotonic() - t0, 2),
            })
        out.append(row)
    if out:
        out[0]["episode_cpu_s"] = round(time.monotonic() - started, 2)
    return out


def compare(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r.get("v2")]
    agree = [r["v1_choice"] in r["v2"]["near_best"] for r in done]
    regret = [r["v2"]["regret"].get(r["v1_choice"], 0.0) for r in done]
    skill_near = [sum(o != "abstain" for o in r["v2"]["near_best"]) for r in done]
    nominal_match = [
        r["v1_outcomes"].get(o) == v["nominal_success"]
        for r in done for o, v in r["v2"]["options"].items() if o in r["v1_outcomes"]
    ]
    rates = [v["rate"] for r in done for v in r["v2"]["options"].values()]
    by_body: dict[str, list[bool]] = defaultdict(list)
    for r, a in zip(done, agree, strict=True):
        by_body[r["body"]].append(a)
    return {
        "decisions": len(rows),
        "relabelled": len(done),
        "not_reproduced": len(rows) - len(done),
        "v1_label_among_v2_near_best": round(statistics.fmean(agree), 4) if agree else None,
        "v1_label_clearly_worse": round(sum(x >= 0.3 for x in regret) / max(1, len(regret)), 4),
        "v1_label_regret_mean": round(statistics.fmean(regret), 4) if regret else None,
        "near_ties_two_or_more_skills": round(sum(n >= 2 for n in skill_near)
                                              / max(1, len(done)), 4),
        "abstain_best": round(sum(r["v2"]["best"] == "abstain" for r in done)
                              / max(1, len(done)), 4),
        "rule_regret_mean": round(statistics.fmean(r["v2"]["scored"]["rule"]["regret"]
                                                   for r in done), 4) if done else None,
        "option_rates_strictly_between_0_and_1": round(sum(0 < x < 1 for x in rates)
                                                       / max(1, len(rates)), 4),
        "nominal_matches_v1_outcome": round(statistics.fmean(nominal_match), 4)
        if nominal_match else None,
        "clear_cut_share": round(statistics.fmean(r["v2"]["clear_cut"] for r in done), 4)
        if done else None,
        "agree_by_body": {b: round(statistics.fmean(a), 3) for b, a in sorted(by_body.items())},
        "rollouts": sum(r["v2"]["rollouts"] for r in done),
        "rollouts_per_decision": round(statistics.fmean(r["v2"]["rollouts"] for r in done), 2)
        if done else None,
        "cpu_s": round(sum(r.get("episode_cpu_s", 0.0) for r in rows), 1),
        "cpu_s_per_decision": round(sum(r.get("episode_cpu_s", 0.0) for r in rows)
                                    / max(1, len(done)), 2),
        "v1_choice_counts": dict(Counter(r["v1_choice"].split("@")[0] for r in done)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.hard.relabel", description=__doc__)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-body", type=int, default=125)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count()))
    parser.add_argument("--seed", default="relabel-trial-v1")
    parser.add_argument("--uzumaki", type=Path, default=None)
    options = parser.parse_args(argv)
    root = str(B.use_uzumaki(options.uzumaki))
    single_thread_blas()
    episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in options.records:
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                episodes[record["episode_id"]].append(record)
    rng = random.Random(options.seed)
    by_body: dict[str, list[str]] = defaultdict(list)
    for episode_id in sorted(episodes):
        by_body[episodes[episode_id][0]["body"]].append(episode_id)
    jobs = []
    for body, ids in sorted(by_body.items()):
        rng.shuffle(ids)
        taken = 0
        for episode_id in ids:
            if taken >= options.per_body:
                break
            records = sorted(episodes[episode_id], key=lambda r: r["step"])
            records = records[: options.per_body - taken]
            jobs.append((body, records, options.epsilon, root))
            taken += len(records)
    options.out.mkdir(parents=True, exist_ok=True)
    log = options.out / "relabels.jsonl"
    done = {json.loads(line)["record_id"] for line in log.read_text().splitlines()} \
        if log.exists() else set()
    jobs = [j for j in jobs if j[1][0]["record_id"] not in done]
    print(f"{sum(len(j[1]) for j in jobs)} decisions in {len(jobs)} episodes", flush=True)
    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(options.workers, maxtasksperchild=20) as pool, log.open("a") as handle:
        for n, rows in enumerate(pool.imap_unordered(relabel_episode, jobs), 1):
            for row in rows:
                handle.write(json.dumps(row) + "\n")
            handle.flush()
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} episodes, wall {time.monotonic() - started:.0f}s",
                      flush=True)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    summary = compare(rows)
    (options.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
