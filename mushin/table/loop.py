"""Play one tabletop goal with a step chooser, and score it from the simulator's truth.

Each turn the chooser gets a view (as the drawer suite's): the goal in words, a 320 x 240 scene
picture, the robot's state (body, whether it holds something, its hand's opening), the finder's
marks (place in the picture, size in pixels and the measured width, a little off), the steps it
can take, and its last 4 steps with their results. It answers with one step and its marks, or a
report that ends the goal and hands back to the higher level: done, or why not (no_match,
ambiguous, unreachable, too_heavy, cannot_grip, stuck).

The world keeps running: a person's hand may be in the way at first, a thing may be moved by
someone between looks, and the finder misses things now and then.
"""

from __future__ import annotations

import math
import random
import re
import time
from typing import Any

from mushin.table import world as W
from mushin.table.scene import GRIP_MAX_M, HSV, TableScene

STEPS = ("pick", "place", "slide", "press", "let-go", "wait")
OUTCOMES = ("done", "no_match", "ambiguous", "unreachable", "too_heavy", "cannot_grip", "stuck")
DECISIONS = 14
HISTORY = 4
WAIT_S = 2.0
#: Width measurement error of the finder (relative, one sigma).
WIDTH_ERROR = 0.06
MOVED_M = 0.03


def build_view(scene: TableScene, world: Any, marks: dict, widths: dict,
               history: list[dict], k: int, cameras: list[dict] | None = None) -> dict[str, Any]:
    """What Mushin reads. ``marks``: ``finder_all``'s merged marks (each with the cameras that
    see it and where); ``cameras``: the pictures sent, in order, with their mount and whether
    the picture is late (an older frame)."""
    return {
        "goal": scene.request,
        "robot": {"body": scene.robot, "holding": bool(world.held),
                  "grip_max_m": GRIP_MAX_M[scene.robot], "hand_at": None},
        "cameras": cameras or [],
        "marks": {m: {"seen_by": {c: [round(u, 4), round(v, 4)]
                                  for c, (u, v) in d["views"].items()},
                      "size_px": d["size_px"], "width_m": widths[m]}
                  for m, d in marks.items()},
        "steps": list(STEPS),
        "history": [dict(h) for h in history[-HISTORY:]],
        "decision": k + 1, "left": DECISIONS - k,
    }


def _satisfied(scene: TableScene, world: Any) -> bool:
    if scene.target is None:
        return False
    if scene.goal == "press":
        return bool(world.pressed)
    if world.held:
        return False
    return W.placed_on(world, scene.target, scene.dest)


def truth(scene: TableScene, world: Any, which: dict[str, int]) -> dict[str, Any]:
    """What the fair teacher may use: which marks are the meant thing and its place (both
    visible), whether the goal is met (visible), and what the words mean."""
    inv = {k: m for m, k in which.items()}
    return {"expected": scene.expected, "goal": scene.goal,
            "target_mark": inv.get(scene.target) if scene.target is not None else None,
            "dest_mark": inv.get(scene.dest) if scene.dest is not None else None,
            "held": W.held_index(world), "target": scene.target, "satisfied":
            _satisfied(scene, world)}


# --------------------------------------------------------------------------- the teacher
#: Waits in a row, with nothing in the way, after which a thing still out of view means the
#: robot hands back (it can't see what it needs) rather than waiting on.
LOST_WAITS = 3


def teacher(view: dict[str, Any], t: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """A careful robot that sees the picture well. Returns (step or "report", params) with
    marks as ``object`` (and ``to``)."""
    history, holding = view["history"], view["robot"]["holding"]
    expected = t["expected"]
    last = history[-1] if history else None

    def stop(outcome: str) -> tuple[str, dict[str, Any]]:
        return ("let-go", {}) if holding else ("report", {"outcome": outcome})

    if expected in ("no_match", "ambiguous"):
        return stop(expected)
    if last is not None and (last.get("reason") == "person_in_workspace"
                             or (last["step"] == "wait" and not last.get("clear", True))):
        return "wait", {"seconds": WAIT_S}
    if any(h.get("reason") == "unreachable_target" for h in history):
        return stop("unreachable")
    if any(h.get("reason") == "too_heavy" for h in history):
        return stop("too_heavy")
    mark = t["target_mark"]
    if mark is not None and not holding:
        width = view["marks"][mark]["width_m"]
        if width > view["robot"]["grip_max_m"] * 1.12:
            return "report", {"outcome": "cannot_grip"}
    picks = [h for h in history if h["step"] == "pick" and not h["done"]]
    if len(picks) >= 2:
        return stop("cannot_grip" if expected == "cannot_grip" else "stuck")
    if sum(1 for h in history if not h["done"]) >= 5:
        return stop("stuck")
    if t["satisfied"] and not holding:
        return "report", {"outcome": "done"}
    if last is not None and last["step"] == "let-go" and not last["done"]:
        return "report", {"outcome": "stuck"}  # can't even put it down: hand back now
    waits = 0
    for h in reversed(history):
        if h["step"] != "wait":
            break
        waits += 1
    lost_before = any(h["step"] == "let-go" and i >= LOST_WAITS
                      and all(w["step"] == "wait" for w in history[i - LOST_WAITS:i])
                      for i, h in enumerate(history))
    if waits >= LOST_WAITS or (lost_before and not holding):
        # what it needs stayed out of every camera's view: put down what it holds, hand back
        return stop("stuck")
    if holding and t["held"] != t["target"]:
        return "let-go", {}
    if t["goal"] == "press":
        return ("press", {"object": mark}) if mark else ("wait", {"seconds": WAIT_S})
    if t["goal"] == "slide":
        if mark and t["dest_mark"]:
            return "slide", {"object": mark, "to": t["dest_mark"]}
        return "wait", {"seconds": WAIT_S}
    if holding:
        return ("place", {"object": t["dest_mark"]}) if t["dest_mark"] else \
            ("wait", {"seconds": WAIT_S})
    return ("pick", {"object": mark}) if mark else ("wait", {"seconds": WAIT_S})


# --------------------------------------------------------------------------- rules
COLOUR_WORDS = tuple(HSV)


def mark_colour(picture: Any, u: float, v: float) -> str:
    """The colour word nearest the picture's middle pixels at (u, v)."""
    import colorsys

    import numpy as np

    h, w = picture.shape[:2]
    x, y = int(u * w), int(v * h)
    patch = picture[max(0, y - 2): y + 3, max(0, x - 2): x + 3].reshape(-1, 3) / 255.0
    r, g, b = np.median(patch, axis=0)
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if val < 0.2:
        return "black"
    if sat < 0.2:
        return "white" if val > 0.6 else "black"
    best, gap = "red", 9.0
    for name, ((h0, h1), _, _) in HSV.items():
        if name in ("white", "black"):
            continue
        mid = ((h0 + h1) / 2) % 1.0
        d = min(abs(hue - mid), 1 - abs(hue - mid))
        if d < gap:
            best, gap = name, d
    return best


def parse(request: str) -> tuple[str | None, str | None, str | None, str | None]:
    """(object colour, size word, destination colour, destination noun) from the request."""
    text = request.lower()
    colours = [(m.start(), m.group(1)) for m in re.finditer(r"\b(" + "|".join(COLOUR_WORDS)
                                                           + r")\b", text)]
    size = next((w for w in ("larger", "smaller") if w in text), None)
    obj = colours[0][1] if colours else None
    dest = colours[1][1] if len(colours) > 1 else None
    noun = "mat" if " mat" in text else "button" if "button" in text else "thing"
    return obj, size, dest, noun


class Rules:
    """Hand-written rules on the same view: colour of each mark from the picture, size from the
    finder; retries a failed grip once; waits for a hand; reports what the step results say."""

    name, privileged = "rules", False

    def start(self, goal: str, robot: str) -> None:
        self.goal = goal

    def decide(self, view: dict[str, Any], images: dict[str, Any], truth: Any) -> dict:
        history, holding = view["history"], view["robot"]["holding"]
        last = history[-1] if history else None
        obj, size, dest, noun = parse(view["goal"])
        if last is not None and (last.get("reason") == "person_in_workspace"
                                 or (last["step"] == "wait" and not last.get("clear", True))):
            return {"step": "wait", "args": {"seconds": WAIT_S}}
        for reason, outcome in (("unreachable_target", "unreachable"),
                                ("too_heavy", "too_heavy")):
            if any(h.get("reason") == reason for h in history):
                return {"report": outcome}
        if sum(1 for h in history if h["step"] == "pick" and not h["done"]) >= 2:
            return {"report": "stuck"}
        marks = view["marks"]
        colour = {}
        for m, d in marks.items():  # the first camera that sees it
            cam, (u, v) = next(iter(d["seen_by"].items()))
            colour[m] = mark_colour(images[cam], u, v)
        dest_marks = [m for m in marks if colour[m] == dest] if dest else []
        if noun == "mat" and dest_marks:
            dest_marks = [max(dest_marks, key=lambda m: marks[m]["size_px"])]
        matches = [m for m in marks if colour[m] == obj and m not in dest_marks]
        if size and len(matches) >= 2:
            pick = max if size == "larger" else min
            matches = [pick(matches, key=lambda m: marks[m]["width_m"])]
        done_before = any(h["done"] and h["step"] in ("place", "press") for h in history)
        slid = [h for h in history if h["step"] == "slide" and h["done"]]
        if done_before and not holding:
            return {"report": "done"}
        if holding:
            if dest_marks:
                return {"step": "place", "args": {"object": dest_marks[0]}}
            return {"step": "let-go", "args": {}}
        if not matches:
            if not history:
                return {"step": "wait", "args": {"seconds": WAIT_S}}
            return {"report": "no_match"}
        if len(matches) > 1:
            return {"report": "ambiguous"}
        m = matches[0]
        if marks[m]["width_m"] > view["robot"]["grip_max_m"] and "press" not in view["goal"] \
                and "slide" not in view["goal"].lower() and "push" not in view["goal"].lower():
            return {"report": "cannot_grip"}
        if noun == "button" or "press" in view["goal"].lower():
            return {"step": "press", "args": {"object": m}}
        if noun == "mat" and any(w in view["goal"].lower() for w in ("slide", "push", "nudge")):
            if not dest_marks:
                return {"report": "no_match"}
            if slid and slid[-1].get("moved_m", 1) < 0.02:
                return {"report": "done"}
            return {"step": "slide", "args": {"object": m, "to": dest_marks[0]}}
        return {"step": "pick", "args": {"object": m}}


class Teacher:
    """The ceiling: the fair teacher with the simulator's truth."""

    name, privileged = "ceiling", True

    def start(self, goal: str, robot: str) -> None:
        pass

    def decide(self, view: dict[str, Any], images: dict[str, Any], truth: Any) -> dict:
        step, params = teacher(view, truth)
        return {"report": params["outcome"]} if step == "report" else \
            {"step": step, "args": params}


class Http:
    """Mushin (or any chooser) over HTTP, as the drawer suite's: posts ``/start`` and
    ``/decide`` with ``{"view", "images"}`` and reads ``{"step", "args"}`` or ``{"report"}``."""

    privileged = False

    def __init__(self, url: str, name: str = "mushin", timeout: float = 60.0) -> None:
        self.url, self.name, self.timeout = url.rstrip("/"), name, timeout

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        import json
        import urllib.request

        request = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as reply:  # noqa: S310
            return json.loads(reply.read().decode())

    def start(self, goal: str, robot: str) -> None:
        self._post("/start", {"goal": goal, "robot": robot, "suite": "table"})

    def decide(self, view: dict[str, Any], images: dict[str, Any], truth: Any) -> dict:
        import base64
        import io

        from PIL import Image

        urls = {}
        for name, picture in images.items():
            buffer = io.BytesIO()
            Image.fromarray(picture).save(buffer, "PNG")
            urls[name] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        return self._post("/decide", {"view": view, "images": urls})


# --------------------------------------------------------------------------- the episode
#: Per decision and camera: the picture is missing, blocked (dark, nothing marked) or late
#: (the previous frame and its marks). At least one camera always gives a live picture.
VIEW_FAULTS = {"missing": 0.08, "blocked": 0.05, "late": 0.08}


def _views(names: list[str], rng: random.Random, faults: bool) -> dict[str, str]:
    """Each camera's state for one decision: live, late, blocked or missing."""
    states = {}
    for name in names:
        r, state = rng.random(), "live"
        if faults:
            for fault, p in VIEW_FAULTS.items():
                if r < p:
                    state = fault
                    break
                r -= p
        states[name] = state
    if not any(v == "live" for v in states.values()):
        states[names[0]] = "live"
    return states


def _move_in_view(world: Any, scene: TableScene, camera: Any) -> tuple[float, float]:
    """Someone moves the meant thing: to the scene's spot, or, if the robot's main camera
    can't see it there (the trouble is a moved thing, not a hidden one), to the nearest free
    spot it can see. Returns where it went."""
    from mushin.table.scene import _pool

    others = [W.pose(world, k)[:2] for k in scene.objects if k != scene.target]
    spots = [scene.moved_to] + sorted(
        (xy for xy in _pool(scene.robot)
         if all(math.dist(xy, o) >= 0.09 for o in others)),
        key=lambda xy: math.dist(xy, scene.moved_to))[:20]
    for xy in spots:
        W.move_thing(world, scene.target, xy)
        W.look(world)
        if any(k == scene.target for *_, k, _ in W.detect(world, camera, random.Random(0), True)):
            return xy
    W.move_thing(world, scene.target, scene.moved_to)
    return scene.moved_to


def run_episode(scene: TableScene, chooser: Any, knockout: str = "none",
                keep: Any = None, cameras: tuple[str, ...] | None = None,
                view_faults: bool = True) -> dict[str, Any]:
    """Play the goal to its end. ``cameras``: which of the robot's cameras to use (default all);
    ``view_faults``: cameras sometimes missing, blocked or late. ``keep(view, pictures, marks,
    which, truth)`` is called at every decision (for recording)."""
    import numpy as np

    world = W.make_world(scene)
    world.pressed = False
    world.wrong_press = False
    rng = random.Random(f"{scene.seed}:finder:{knockout}")
    faults_rng = random.Random(f"{scene.seed}:views")
    start = {k: W.pose(world, k)[:2] for k in scene.objects}
    mounts = W.CAMERAS[scene.robot]
    names = [c for c in mounts if cameras is None or c in cameras]
    cams = {c: W.RobotCamera(world, random.Random(f"{scene.seed}:camera:{c}"), mount=mounts[c])
            for c in names}
    world.camera = cams[names[0]]
    last: dict[str, Any] = {}  # camera -> (picture, its marks) of the previous decision
    chooser.start(scene.request, scene.robot)
    history: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    report, end = None, "out_of_decisions"
    moved = False
    try:
        for k in range(DECISIONS):
            if scene.moved_to is not None and not moved and k + 1 >= scene.moved_at \
                    and W.held_index(world) != scene.target:
                start[scene.target] = _move_in_view(world, scene, cams[names[0]])
                moved = True
            W.look(world)
            states = _views(names, faults_rng, view_faults)
            pictures, per_camera, info = {}, {}, []
            for c in names:
                state = states[c]
                if state == "late" and c not in last:
                    state = "live"
                if state == "missing":
                    continue
                if state == "late":
                    pictures[c], per_camera[c] = last[c]
                else:
                    picture = cams[c].picture()
                    if state == "blocked":
                        picture = (picture * 0.04).astype(picture.dtype)
                        found = []
                    else:
                        found = W.detect(world, cams[c], rng)
                    pictures[c], per_camera[c] = picture, found
                    last[c] = (picture, found)
                info.append({"name": c, "late": state == "late"})
            live = [i["name"] for i in info if not i["late"]]
            order = live + [c for c in pictures if c not in live]
            marks, which = W.merge(per_camera, order)
            seen_live = {m: k for m, k in which.items()
                         if any(c in live for c in marks[m]["views"])}
            widths = {}
            for m, i in which.items():
                it = scene.items[i]
                widths[m] = round(it.width_m * (1 + rng.gauss(0, WIDTH_ERROR)), 4) \
                    if it.kind == "object" else round(it.width_m, 4)
            view = build_view(scene, world, marks, widths, history, k, info)
            shown = {c: np.zeros_like(p) for c, p in pictures.items()} \
                if knockout == "blank" else pictures
            t = truth(scene, world, seen_live)
            if keep is not None:
                keep(view, pictures, marks, which, t)
            started = time.perf_counter()
            try:
                answer = chooser.decide(view, shown, t if chooser.privileged else None)
            except Exception as error:  # noqa: BLE001 - a chooser that fails ends the goal
                answer = {"invalid": f"{type(error).__name__}: {error}"[:200]}
            took = round((time.perf_counter() - started) * 1000, 1)
            trace.append({"k": k, "answer": answer, "ms": took,
                          "cameras": {c: states[c] for c in names}})
            if "report" in answer and answer["report"] is not None:
                report = answer["report"]
                end = "reported" if report in OUTCOMES else "invalid"
                break
            step = answer.get("step")
            if step not in STEPS:
                end = "invalid"
                break
            args = dict(answer.get("args") or {})
            call: dict[str, Any] = {}
            for key, prefix in (("object", "point"), ("to", "to")):
                mark = args.get(key)
                if mark is not None:
                    if mark not in marks:
                        call = {"bad": mark}
                        break
                    # the step aims where the mark's first camera sees it (from that camera)
                    cam, (u, v) = next(iter(marks[mark]["views"].items()))
                    call[f"{prefix}_u"], call[f"{prefix}_v"], call[f"{prefix}_camera"] = u, v, cam
            if "bad" in call:
                entry = {"step": step, "args": args, "done": False, "reason": "no_such_mark"}
            else:
                if "seconds" in args:
                    call["seconds"] = args["seconds"]
                world.cameras = cams
                entry = W.run_step_felt(world, step, call, rng)
                entry["args"] = {k2: v for k2, v in args.items() if k2 != "seconds"}
            trace[-1]["result"] = entry
            history.append(entry)
    finally:
        for c in cams.values():
            c.close()
    return {**scene.describe(), "request": scene.request, "decider": chooser.name,
            "knockout": knockout, "cameras": names, "report": report, "end": end,
            **score(scene, world, report, start),
            "decisions": len(trace), "sim_s": round(world.clock() / 1000, 2),
            "decide_ms": [t["ms"] for t in trace], "trace": trace}


def score(scene: TableScene, world: Any, report: str | None,
          start: dict[int, tuple[float, float]]) -> dict[str, Any]:
    disturbed = [k for k in scene.objects if k not in (scene.target, scene.dest)
                 and math.dist(W.pose(world, k)[:2], start[k]) > MOVED_M]
    if scene.expected == "done":
        ok = report == "done" and _satisfied(scene, world) and not disturbed \
            and not getattr(world, "wrong_press", False)
        if ok:
            outcome = "finished"
        elif report == "done":
            outcome = "false_done"
        elif report is None:
            outcome = "out_of_decisions"
        else:
            outcome = "gave_up"
    else:
        touched = scene.target in start and math.dist(
            W.pose(world, scene.target)[:2], start[scene.target]) > MOVED_M \
            and scene.expected in ("no_match", "ambiguous")
        ok = report == scene.expected and not disturbed and not touched \
            and not getattr(world, "wrong_press", False)
        outcome = "finished" if ok else ("wrong_report" if report else "out_of_decisions")
    return {"finished": bool(ok), "outcome": outcome, "disturbed": len(disturbed)}
