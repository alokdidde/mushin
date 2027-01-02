"""Score choosers on tabletop goals seen through the robots' own mounted cameras.

Every robot x goal x trouble family gets ``--per-cell`` scenes (dev seeds, never training ones;
test wordings and new colours and shapes included). Each chooser plays the same scenes; one
line per goal goes to ``results.jsonl`` as it is played, so a run that is cut off keeps what it
has, and ``--resume`` plays only what is missing.

    python -m mushin.table.evaluate --out runs/table --deciders rules,ceiling
    python -m mushin.table.evaluate --out runs/table --deciders mushin \\
        --http-url http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from mushin.table import loop as L
from mushin.table import scene as S
from mushin.table import world as W

SEED = "mushin-dev-table"
ROBOTS = ("panda", "g1", "spot")


def cells(robots: list[str], per_cell: int, skip: tuple[str, ...]) -> list[tuple]:
    return [(r, g, f, i) for r in robots for g in S.goals(r) for f in S.families(g)
            if f not in skip for i in range(per_cell)]


def _chooser(name: str, url: str | None) -> Any:
    if name == "rules":
        return L.Rules()
    if name == "ceiling":
        return L.Teacher()
    return L.Http(url, name)


_OPTIONS: dict[str, Any] = {}


def _play(job: tuple) -> list[dict[str, Any]]:
    robot, goal, family, i = job
    scene = S.draw(f"{SEED}:{robot}:{goal}:{family}:{i}", robot, goal, family, "dev")
    if scene is None:
        return [{"scene_id": f"none-{robot}-{goal}-{family}-{i}", "robot": robot, "goal": goal,
                 "family": family, "decider": None, "skipped": True}]
    out = []
    for name in _OPTIONS["deciders"]:
        started = time.monotonic()
        try:
            cameras = None
            if _OPTIONS.get("camera"):  # one named camera only (main = the robot's first)
                names = list(W.CAMERAS[robot])
                cameras = (names[0] if _OPTIONS["camera"] == "main" else _OPTIONS["camera"],)
            result = L.run_episode(scene, _chooser(name, _OPTIONS["url"]), cameras=cameras)
        except Exception as error:  # noqa: BLE001 - one broken goal must not stop the run
            result = {"finished": False, "outcome": f"crash: {error!r}"[:200], "report": None,
                      "trace": []}
        ms = [t.get("ms") for t in result.get("trace", []) if t.get("ms") is not None]
        out.append({"scene_id": scene.scene_id, "robot": robot, "goal": goal, "family": family,
                    "request": scene.request, "expected": scene.expected, "decider": name,
                    "finished": bool(result["finished"]), "outcome": result.get("outcome"),
                    "report": result.get("report"), "decisions": len(result.get("trace", [])),
                    "decide_ms": ms, "wall_s": round(time.monotonic() - started, 1),
                    "trace": result.get("trace", [])})
    return out


def _init(options: dict[str, Any]) -> None:
    _OPTIONS.update(options)


def summary(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    rows = [r for r in rows if not r.get("skipped")]
    table: dict[str, Any] = defaultdict(lambda: [0, 0])
    for r in rows:
        for key in (r["decider"], f"{r['decider']}|{r['robot']}", f"{r['decider']}|{r['goal']}",
                    f"{r['decider']}|{r['family']}"):
            table[key][0] += r["finished"]
            table[key][1] += 1
    return {k: {"finished": v[0], "goals": v[1], "pct": round(100 * v[0] / v[1], 1)}
            for k, v in sorted(table.items())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.table.evaluate", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robots", default=",".join(ROBOTS))
    parser.add_argument("--per-cell", type=int, default=4)
    parser.add_argument("--deciders", default="rules,ceiling")
    parser.add_argument("--http-url", default=None)
    parser.add_argument("--skip-families", default="")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--camera", default=None,
                        help="one camera only: main (each robot's first) or a camera's name")
    o = parser.parse_args(argv)
    o.out.mkdir(parents=True, exist_ok=True)
    results = o.out / "results.jsonl"
    jobs = cells(o.robots.split(","), o.per_cell,
                 tuple(f for f in o.skip_families.split(",") if f))
    if o.resume and results.exists():
        done = {(r["robot"], r["goal"], r["family"], r.get("i"))
                for r in map(json.loads, results.open())}
        jobs = [j for j in jobs if j not in done]
    options = {"deciders": o.deciders.split(","), "url": o.http_url, "camera": o.camera}
    started = time.monotonic()
    with results.open("a") as sink:
        def write(rows: list[dict[str, Any]], job: tuple, k: int) -> None:
            for row in rows:
                sink.write(json.dumps({**row, "i": job[3]}) + "\n")
            sink.flush()
            if k % 10 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} goals, {time.monotonic() - started:.0f} s",
                      file=sys.stderr, flush=True)

        if o.jobs > 1:
            with multiprocessing.get_context("fork").Pool(o.jobs, _init, (options,)) as pool:
                for k, (job, rows) in enumerate(
                        zip(jobs, pool.imap(_play, jobs), strict=True), 1):
                    write(rows, job, k)
        else:
            _init(options)
            for k, job in enumerate(jobs, 1):
                write(_play(job), job, k)
    report = summary(results)
    (o.out / "summary.json").write_text(json.dumps(report, indent=1))
    for name in options["deciders"]:
        if name in report:
            print(name, report[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
