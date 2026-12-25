"""Can the right object be found without the pictures? (It must not be.)

    python -m mushin.multi.leak --train-pairs 3000 --test-pairs 600 [--workers 4] [--out FILE]
    python -m mushin.multi.leak --data DIR --test DIR [--out FILE]

Builds the first decision of many pairs exactly as ``mushin.multi.build`` does (same scenes, same
settling, same text), without rendering or labelling, then fits text-only models on one set of
seeds and scores them on another:

- ``boosted``: gradient boosting that scores each listed object from every number and word in the
  text (positions, order, counts, the goal's words);
- ``words``: logistic regression on the raw text's word and character n-grams, to catch anything
  the hand-made features miss.

With ``--data`` and ``--test`` it reads the first decisions of built datasets instead: the very
records a model trains on and is scored on.

The answer is an object id, or "none" when nothing on the table fits. Reported per number of
objects next to blind guessing, with pair accuracy (both twins right). A text-only model gives
both twins the same answer when their text is identical, so its pair accuracy must be zero.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mushin.data import bodies as B
from mushin.hard.scenario import single_thread_blas
from mushin.multi import scene as S

MARGIN = 0.05
NONE = "none"


class _First:
    """Stops at the first decision and keeps the request."""

    def __init__(self) -> None:
        self.request: dict[str, Any] = {}

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        self.request = request
        return {"action": "abstain", "reason": "leak check"}


def first_text(job: tuple[str, str, int, str]) -> list[dict[str, Any]]:
    body_name, family, index, root = job
    B.use_uzumaki(Path(root))
    import mujoco
    from uzumaki.baseline import BASELINE_BUDGETS
    from uzumaki.sim.run import run_sim_case

    from mushin.data.generate import episode_seed
    from mushin.multi.build import shown
    from mushin.multi.look import SceneFrames

    body = B.BODIES[body_name]
    rig = body.rig()
    seed = episode_seed(family, body_name, index)
    case, scenes, _ = S.make_pair(body, seed)
    out = []
    for scene in scenes:
        live, first = scene.fresh(), _First()
        with S.playing(live):
            _, world = run_sim_case(
                S.case_for(case, scene),
                S.snapshot(len(scene.things), root, scene.disturbance.get("skill")),
                selector=first, planner_id="mushin-leak", budgets=BASELINE_BUDGETS,
                rig=S.rig_with(rig, scene), bodies=S.SKILL_BODIES)
        # The camera's geometry without drawing: the same numbers the built records hold.
        frames = SceneFrames(rig.camera, None, None, seed, len(scene.things),
                             family == S.TEST_FAMILY, scene.disturbance)
        view = mujoco.MjvScene(world.model, maxgeom=2000)
        mujoco.mjv_updateScene(world.model, world.data, mujoco.MjvOption(), None,
                               frames._scene_camera(nominal=True), mujoco.mjtCatBit.mjCAT_ALL, view)
        frames.renderer = type("View", (), {"scene": view})()
        uv = {name: frames._uv([*S.settled_pose(world, live, i)[:2], 0.0])
              for i, name in enumerate(scene.ids)}
        out.append({
            "seed": seed, "twin": scene.twin, "body": body_name, "kind": scene.kind,
            "count": len(scene.things), "goal": scene.goal_text, "named": scene.named,
            "observation": shown(first.request, uv),
            "skills": [e["skill_id"] for e in first.request["eligible"]],
            "answer": live.goal_id or NONE,
        })
    return out


def rows_of(data: Path) -> list[dict[str, Any]]:
    """The first decisions of a built dataset's scorable pairs, in ``first_text``'s form."""
    from mushin.data.splits import read_records
    from mushin.multi.pairs import right_answer, scorable

    return [{
        "seed": r["seed"], "twin": r["faults"]["scene"]["twin"], "body": r["body"],
        "kind": r["faults"]["scene"]["kind"], "count": len(r["observation"]["objects"]),
        "goal": r["task"]["goal"], "named": r["faults"]["scene"]["named"],
        "observation": r["observation"],
        "skills": [o["skill_id"] for o in r["options"] if o["kind"] == "skill"],
        "answer": right_answer(r),
    } for pair in scorable(read_records(data / "records.jsonl")) for r in pair]


def text_of(row: dict[str, Any]) -> str:
    return json.dumps([row["body"], row["goal"], row["observation"], row["skills"]],
                      sort_keys=True)


def _features(row: dict[str, Any]) -> list[list[float]]:
    """One row per possible answer (each listed object, then "none")."""
    objects, o = row["observation"]["objects"], row["observation"]
    words = [*S.COLOURS, *S.SHAPES, "largest", "smallest"]
    tx, ty = o["target_pose"]["x_m"], o["target_pose"]["y_m"]
    shared = [len(objects), S.ARM_BODIES.index(row["body"]), tx, ty,
              float(o["gripper_state"] == "holding"),
              S.IDS.index(o["held_object"]) if o["held_object"] else -1,
              len(row["skills"]), len(row["goal"]),
              *(float(w in row["named"]) for w in words)]
    # Third decimals and beyond could carry a trace of an object's size through how it settled.
    spots = [[p["x_m"], p["y_m"], *p["image"], (p["x_m"] * 1000) % 10, (p["y_m"] * 1000) % 10]
             for p in objects.values()]
    out = []
    for i, (name, spot) in enumerate(zip(objects, spots, strict=True)):
        ranks = [sum(s[k] < spot[k] for s in spots) for k in range(4)]
        near = min(((spot[0] - s[0]) ** 2 + (spot[1] - s[1]) ** 2) ** 0.5
                   for j, s in enumerate(spots) if j != i) if len(spots) > 1 else 9.0
        reach = ((spot[0] - tx) ** 2 + (spot[1] - ty) ** 2) ** 0.5
        out.append([0.0, S.IDS.index(name), *spot, *ranks, near, reach, *shared])
    out.append([1.0, -1, *[0.0] * 12, *shared])
    return out


def score(rows: list[dict[str, Any]], answers: list[str]) -> dict[str, Any]:
    right = [a == r["answer"] for a, r in zip(answers, rows, strict=True)]
    by_count: dict[int, list[bool]] = defaultdict(list)
    pairs: dict[str, list[bool]] = defaultdict(list)
    for ok, row in zip(right, rows, strict=True):
        by_count[row["count"]].append(ok)
        pairs[row["seed"]].append(ok)
    return {"accuracy": round(sum(right) / len(right), 4),
            "by_objects": {str(k): round(sum(v) / len(v), 4) for k, v in sorted(by_count.items())},
            "pair_accuracy": round(sum(all(v) for v in pairs.values()) / len(pairs), 4)}


def check(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def options(row: dict[str, Any]) -> list[str]:
        return [*row["observation"]["objects"], NONE]

    x = [f for row in train for f in _features(row)]
    y = [o == row["answer"] for row in train for o in options(row)]
    boosted = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    boosted.fit(np.array(x), np.array(y))
    flat = boosted.predict_proba(np.array([f for r in test for f in _features(r)]))[:, 1]
    answers, at = [], 0
    for row in test:
        names = options(row)
        answers.append(names[int(np.argmax(flat[at: at + len(names)]))])
        at += len(names)

    vector = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True)
    words = LogisticRegression(max_iter=300)
    words.fit(vector.fit_transform(map(text_of, train)), [r["answer"] for r in train])
    probs = words.predict_proba(vector.transform(map(text_of, test)))
    known = list(words.classes_)
    texts = []
    for row, p in zip(test, probs, strict=True):
        allowed = options(row)
        texts.append(max(allowed, key=lambda o, p=p: p[known.index(o)] if o in known else -1.0))

    # The best blind guess: one of the listed objects, uniformly (answers are spread evenly).
    guess = {str(n): round(sum(r["answer"] != NONE for r in test if r["count"] == n)
                           / max(1, sum(r["count"] == n for r in test)) / n, 4)
             for n in sorted({r["count"] for r in test})}
    overall = round(sum(guess[str(r["count"])] for r in test) / len(test), 4)
    pairs: dict[str, set[str]] = defaultdict(set)
    for row in test:
        pairs[row["seed"]].add(text_of(row))
    out = {
        "train_decisions": len(train), "test_decisions": len(test),
        "test_by_objects": dict(Counter(str(r["count"]) for r in test)),
        "identical_text_pairs": round(sum(len(v) == 1 for v in pairs.values()) / len(pairs), 4),
        "guessing": {"accuracy": overall, "by_objects": guess},
        "boosted": score(test, answers), "words": score(test, texts),
    }
    out["passes"] = all(out[m]["accuracy"] <= overall + MARGIN for m in ("boosted", "words"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.multi.leak", description=__doc__)
    parser.add_argument("--train-pairs", type=int, default=3000)
    parser.add_argument("--test-pairs", type=int, default=600)
    parser.add_argument("--start", type=int, default=500_000, help="first index (unused by builds)")
    parser.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count()))
    parser.add_argument("--uzumaki", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--data", type=Path, help="built training dataset")
    parser.add_argument("--test", type=Path, help="built test dataset")
    options = parser.parse_args(argv)
    if bool(options.data) != bool(options.test):
        parser.error("--data and --test go together")
    if options.data:
        return _report(check(rows_of(options.data), rows_of(options.test)), options.out)
    root = str(B.use_uzumaki(options.uzumaki))
    single_thread_blas()
    names, total = S.ARM_BODIES, options.train_pairs + options.test_pairs
    jobs = [(names[i % len(names)], S.FAMILY, options.start + i, root) for i in range(total)]
    started = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(options.workers) as pool:
        pairs = pool.map(first_text, jobs, chunksize=20)
    train = [r for p in pairs[: options.train_pairs] for r in p]
    test = [r for p in pairs[options.train_pairs:] for r in p]
    return _report({**check(train, test), "wall_s": round(time.monotonic() - started)},
                   options.out)


def _report(result: dict[str, Any], out: Path | None) -> int:
    print(json.dumps(result, indent=1))
    if out is not None:
        out.write_text(json.dumps(result, indent=1))
    return 0 if result["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
