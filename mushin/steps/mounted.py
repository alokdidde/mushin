"""The Uzumaki drawer suite seen from cameras mounted on the robot (Mushin side only).

The suite (uzumaki PR 55) draws its pictures from a free-floating scene camera with the robot's
body left out. A real robot only has the cameras it carries, and its own arm gets in their way.
``patch()`` swaps the suite's ``SceneCamera`` for the robot's main mounted camera
(``mushin.table.world.CAMERAS``: Panda's mast, G1's head, Spot's front camera; fixed to the
body, so a picture's points stay valid while the arm moves), draws the robot, and points the
world's ``scene_view`` at that camera, so the finder's marks, the teacher's truth and the steps'
aiming all use the same picture. ``MUSHIN_SECOND_CAMERA=1`` also sends the robot's second
camera (by its name, without marks).

The frozen suites stay as they are: this patches them in its own process only.

    python -m mushin.steps.mounted run --suite e2e-drawers-v2 --deciders rules,ceiling ...
"""

from __future__ import annotations

import json
import os
import random
import sys
from typing import Any

#: The drawer pictures' camera per robot (one fixed to the body; see the module text).
DRAWER_CAMERA = {"panda": "mast", "g1": "head", "spot": "front"}


#: The handle finder on a mounted camera stands in for a detector (YOLO): every handle the
#: camera can see (in frame, nothing in front of it) is found, except a share missed, with a
#: little jitter; its length in pixels is measured from the handle's ends.
MISS = 0.04
JITTER = 0.006
KNOWN_COLOURS = ("blue", "red", "yellow", "grey")
#: How far (fraction of the picture's height) a handle must shift for rules to count its drawer
#: as moved, on a mounted camera.
MOVED_SHIFT = 0.025
#: The last picture and what the finder saw in it (this process).
LAST: dict[str, Any] = {"image": None, "bars": [], "depth": {}}
#: Error of the stereo camera's depth (m).
DEPTH_ERROR_M = 0.008


def depth_of(bar: Any) -> float | None:
    """The measured depth of a bar from the last picture (``MUSHIN_DEPTH`` runs only)."""
    if not os.environ.get("MUSHIN_DEPTH"):
        return None
    return LAST["depth"].get((bar.u, bar.v))


def _bars(world: Any, camera: Any, rng: random.Random) -> list[Any]:
    import math

    from uzumaki_skills.mushin_eval.finder import Bar

    out = []
    depths: dict[tuple[float, float], float] = {}
    LAST["depth"] = depths
    eye = camera.frame()[0]
    for drawer in world.case.drawers:
        point = world.handle_pos(drawer)
        at = camera.uv(point)
        if at is None or not (0.02 < at[0] < 0.98 and 0.02 < at[1] < 0.98):
            continue
        if not _clear(world, camera, eye, point) or rng.random() < MISS:
            continue
        pull = math.radians(drawer.pull_deg)
        side = (-math.sin(pull) * drawer.handle_m / 2, math.cos(pull) * drawer.handle_m / 2, 0.0)
        a = camera.uv(point + side)
        b = camera.uv(point - side)
        length = 320 * math.dist(a, b) if a is not None and b is not None else 10.0
        # The detector's colour classes are the trained ones; a new colour reads as unknown.
        colour = drawer.color if drawer.color in KNOWN_COLOURS else "unknown"
        bar = Bar(colour=colour, u=round(at[0] + rng.gauss(0, JITTER), 4),
                  v=round(at[1] + rng.gauss(0, JITTER), 4), length_px=float(length),
                  height_px=3.0, pixels=int(length * 3))
        out.append(bar)
        # The stereo camera's depth: how far the handle stands out from its chest's front,
        # measured (about 8 mm of error), i.e. how far its drawer is open.
        adr = world._drawer_qpos.get(drawer.name)
        opening = float(world.data.qpos[adr]) if adr is not None else 0.0
        depths[(bar.u, bar.v)] = round(max(0.0, opening + rng.gauss(0, DEPTH_ERROR_M)), 2)
    # A real detector also marks things that aren't handles now and then (a table edge, the
    # robot's own joint): ``MUSHIN_FALSE_MARKS`` is the chance of one such mark per picture
    # (training data only; Mushin must check each mark against the request).
    if rng.random() < float(os.environ.get("MUSHIN_FALSE_MARKS", "0")):
        length = rng.uniform(8.0, 40.0)
        bar = Bar(colour=rng.choice(("grey", "grey", "unknown")),
                  u=round(rng.uniform(0.08, 0.92), 4), v=round(rng.uniform(0.1, 0.9), 4),
                  length_px=length, height_px=3.0, pixels=int(length * 3))
        out.append(bar)
        depths[(bar.u, bar.v)] = round(rng.uniform(0.0, 0.03), 2)
    from uzumaki_skills.mushin_eval.finder import label

    return label(out)


def _clear(world: Any, camera: Any, eye: Any, point: Any) -> bool:
    """Nothing but the handle itself (within 2.5 cm of its centre) between camera and handle."""
    import mujoco
    import numpy as np

    direction = np.asarray(point, dtype=float) - eye
    length = float(np.linalg.norm(direction))
    geom = np.array([-1], dtype=np.int32)
    hit = mujoco.mj_ray(world.model, world.data, eye, direction / length, None, 1, camera.body,
                        geom)
    return hit < 0 or hit >= length - 0.025


class MountedSceneCamera:
    """``SceneCamera``'s duck: the robot's own mounted camera, robot drawn."""

    def __init__(self, world: Any) -> None:
        from mushin.table import world as W

        robot = world.rig.name
        mounts = W.CAMERAS[robot]
        main = DRAWER_CAMERA[robot]
        key = f"{world.case.request}|{[d.name for d in world.case.drawers]}"
        self.world = world
        self.camera = W.RobotCamera(world, random.Random(f"{key}:{main}"), mount=mounts[main])
        self.second = None
        share = os.environ.get("MUSHIN_SECOND_CAMERA")  # "1" always, or a share of goals
        if share and random.Random(f"{key}:two").random() < float(share):
            name = next(c for c in mounts if c != main)
            self.second = (name, W.RobotCamera(world, random.Random(f"{key}:{name}"),
                                               mount=mounts[name]))
        self.rng = random.Random(f"{key}:finder")
        self.view = self._view()
        world.scene_view = lambda: self.view
        world.model.vis.global_.fovy = self.camera.fovy

    def _view(self) -> tuple[float, float, float, float, float, float]:
        eye, azimuth, elevation = self.camera.angles()
        f = self.camera.frame()[1]
        x, y, z = (float(c) for c in eye + f * 0.5)
        return (x, y, z, 0.5, azimuth, elevation)

    def picture(self) -> Any:
        """The main camera now; the scene view is frozen at this moment, so the picture's
        points mean the same place when a step runs. G1 swings its arm aside to look (not
        while it holds a handle) and back to where it was."""
        from mushin.table import world as W

        world = self.world
        robot = world.rig.name
        back = None
        if robot in W.ASIDE and world.handle_held is None:
            bx, by = world.rig.base_xy
            joints = world.arms[0].joints
            for side, ahead, h in W.ASIDE[robot]:
                q = world.kin.solve((bx + side, by + ahead, h), 1.5708)
                if q is not None:
                    back = world.data.ctrl[joints].copy()
                    world._move(q, 0.8)
                    break
        self.view = self._view()
        image = self.camera.picture()
        LAST["image"], LAST["bars"] = image, _bars(world, self.camera, self.rng)
        LAST["extra"] = self.extra()  # taken now too, with the arm still out of the way
        if back is not None:
            world._move(back, 0.8)
        return image

    def extra(self) -> dict[str, Any]:
        return {} if self.second is None else {self.second[0]: self.second[1].picture()}

    def close(self) -> None:
        self.camera.close()
        if self.second is not None:
            self.second[1].close()


def patch() -> None:
    """Use the robot's mounted camera in this process's suite loop (and tell the finder that
    the robot's own body is in the pictures)."""
    from uzumaki_skills.mushin_eval import loop

    os.environ["MUSHIN_MOUNTED"] = "1"
    if getattr(loop.SceneCamera, "_mushin_mounted", False):
        return
    MountedSceneCamera._mushin_mounted = True  # type: ignore[attr-defined]
    loop.SceneCamera = MountedSceneCamera

    import numpy as np
    from uzumaki_skills.mushin_eval import deciders, view

    from mushin.steps import finder, suite_data

    def found(image: Any, *args: Any, **kwargs: Any) -> list[Any]:
        """The detector's handles for the picture just taken; none in a blank or other
        picture (a knock-out)."""
        last = LAST["image"]
        if last is None or image is None:
            return []
        image = np.asarray(image)
        if image.shape != last.shape or not np.array_equal(image, last):
            return []
        return list(LAST["bars"])

    from uzumaki_skills.mushin_eval import finder as suite_finder

    def found_grey(image: Any, grey: bool = False) -> list[Any]:
        return found(image)

    deciders.find_bars = found_grey
    suite_finder.find_bars = found_grey
    finder.find_handles = found
    suite_data._found = found

    # The server finds handles in the picture it gets; it gets the detector's marks too.
    keys = set(view.VIEW_KEYS) | {"marks"}
    view.VIEW_KEYS = frozenset(keys) if isinstance(view.VIEW_KEYS, frozenset) else keys
    build = loop.build_view

    def build_view(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = build(*args, **kwargs)
        out["marks"] = [{"u": b.u, "v": b.v, "length_px": round(b.length_px),
                         **({"out_m": depth_of(b)} if depth_of(b) is not None else {})}
                        for b in LAST["bars"]]
        return out

    loop.build_view = build_view

    # Rules tell a drawer moved by how far its handle went down (opening) or up (shutting) in
    # the picture, tuned for the old camera, which looked at the fronts head on. A mounted
    # camera sees them from the robot's side and at other angles: the handle moving at all, by
    # a few pixels, is the sign there.
    def moved(self: Any) -> bool:
        import math

        assert self.target is not None and self.first is not None
        return math.hypot((self.target.u - self.first.u) * 4 / 3,
                          self.target.v - self.first.v) >= MOVED_SHIFT

    for kind in vars(deciders).values():
        if isinstance(kind, type) and "_moved" in vars(kind):
            kind._moved = moved
    knock = loop.knock_out

    def knock_out(image: Any, kind: str, *args: Any, **kwargs: Any) -> Any:
        if kind in ("blank", "noise", "swap"):
            LAST["bars"] = []  # the detector sees what the decider is shown
        return knock(image, kind, *args, **kwargs)

    loop.knock_out = knock_out


_SKIP: set[str] = set()
_PLAY: list[Any] = []


def _play_rest(job: Any) -> list[dict[str, Any]]:
    """Play a scene unless a cut-off run already has it (``MUSHIN_SKIP_DONE``)."""
    return [] if job[0].scene_id in _SKIP else _PLAY[0](job)


def main(argv: list[str] | None = None) -> int:
    from mushin.steps.suite_data import _uzumaki

    _uzumaki()
    patch()
    if os.environ.get("MUSHIN_STRESS"):
        from mushin.steps import stress

        stress.patch(stress.settings())
    from uzumaki_skills.mushin_eval import __main__ as suite

    done = os.environ.get("MUSHIN_SKIP_DONE")  # a results.jsonl from a run that was cut off
    if done:
        _SKIP.update(json.loads(line)["scene_id"] for line in open(done) if line.strip())
        _PLAY.append(suite._play)
        suite._play = _play_rest
    suite_main = suite.main

    return int(suite_main(argv if argv is not None else sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
