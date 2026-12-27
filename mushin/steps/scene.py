"""Drawer worlds for short goals, with the trouble a step planner must get through.

A ``StepScene`` is one episode's setup: a robot, chests with 1 to 4 handles, a request in words,
and at most one kind of trouble. ``StepScene.world()`` builds the uzumaki drawer world (needs an
uzumaki checkout with ``uzumaki_skills.steps``, PR 53), and ``StepWorld`` wraps it: it calls the
step tools, injects the trouble, and turns the world's observation into what the planner may see.

What the planner sees: the request, each handle's measured position, how far its drawer is open
and whether the arm can reach it (code measures these), the hand's state, whether a person is in
the way, and the camera pictures. Never the handles' colours or sizes, which handle the request
means, or whether a drawer is jammed: those are the answer key (``StepWorld.truth``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import math
import random
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

#: Kinds of trouble, each with what it does.
TROUBLES = {
    "none": "nothing goes wrong",
    "misgrasp": "the first grab misses",
    "misgrasp_twice": "the first two grabs miss",
    "slip": "the grip slips off part way through the first pull",
    "sticky": "the drawer is stuck on the first pull, then frees",
    "jammed": "the drawer never moves",
    "moved": "someone shuts the drawer again after it was opened",
    "hand": "a person's hand is in the workspace for the first few seconds",
    "no_match": "no handle fits the request",
    "two_match": "two handles fit the request equally",
    "unreachable": "the arm cannot reach the handle (a body that cannot grip a handle)",
    "already": "the goal is already met when the request comes",
    "wrong_held": "the hand starts on another handle than the one the request means",
}
#: Robots that can work the drawers, and robots that can reach but never grip a handle.
DRAWER_BODIES = ("panda", "spot")
NO_GRIP_BODIES = ("g1", "go1", "so101")
#: Held out of training: Spot hooks the bar with a closed jaw instead of gripping it.
HELD_OUT_BODY = "spot"
TRAIN_COLORS = ("blue", "red", "yellow", "grey")
NEW_COLORS = ("orange", "purple")
EXTRA_RGBA = {
    "green": [0.15, 0.65, 0.25, 1.0],
    "orange": [0.98, 0.5, 0.08, 1.0],
    "purple": [0.55, 0.2, 0.75, 1.0],
}
HANDLE_IDS = ("h1", "h2", "h3", "h4")
OPEN_M = 0.05
SHUT_M = 0.008
OPEN_TO_M = 0.065
#: Joint friction that holds a drawer shut against a pull.
JAM_FRICTION = 400.0
IMAGE_SIZE = 384
JPEG_QUALITY = 85
FORCE_UNKNOWN_SHARE = 0.25


def _unit(seed: str, label: str) -> float:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / (2**64 - 1)


@cache
def _register() -> None:
    import uzumaki_skills
    from uzumaki_skills import scene as US

    uzumaki_skills.register()
    for name, rgba in EXTRA_RGBA.items():
        US.HANDLE_RGBA.setdefault(name, rgba)


@dataclasses.dataclass(frozen=True)
class StepScene:
    body: str
    seed: str
    goal: str = "open_drawer"  # or close_drawer
    trouble: str = "none"
    several: bool = True
    #: Handle colours come from NEW_COLORS (never in training).
    new_colors: bool = False
    #: Pictures with a light and camera style never in training.
    new_look: bool = False

    @property
    def scene_id(self) -> str:
        return f"{self.body}-{self.goal}-{self.trouble}-{self.seed}"

    def case(self) -> tuple[Any, dict[str, Any]]:
        """The uzumaki case and the answer key: which handle the request means (``None``: none
        fits), the colour and length of every handle, and the request."""
        _register()
        from uzumaki.sim import arm
        from uzumaki_skills.cases import generate_case

        rig = arm.rig_named(self.body)
        several = self.several or self.trouble in ("no_match", "two_match", "wrong_held")
        case = generate_case(rig, self.seed, self.goal, several=several)
        drawers = list(case.drawers)
        target = next((d for d in drawers if d.name == case.target_drawer), drawers[0])
        palette = NEW_COLORS + ("blue",) if self.new_colors else TRAIN_COLORS
        rng = random.Random(self.seed + ":colors")
        colors = [rng.choice(palette) for _ in drawers]
        lengths = [d.handle_m for d in drawers]
        meant: str | None = target.name
        if self.trouble == "two_match":
            twin = next(d for d in drawers if d.name != target.name)
            colors[drawers.index(twin)] = colors[drawers.index(target)]
        request, how = _describe(drawers, target, colors, lengths, rng, self.goal)
        if self.trouble == "two_match":
            color = colors[drawers.index(target)]
            request = _verb(self.goal) + f" the drawer with the {color} handle."
            how = "color"
            meant = None
        if self.trouble == "no_match":
            missing = [c for c in palette if c not in colors] or ["white"]
            request = _verb(self.goal) + f" the drawer with the {rng.choice(missing)} handle."
            how, meant = "color", None
        if request is None:  # nothing in words picks it out: give the target its own colour
            t = drawers.index(target)
            others = [c for k, c in enumerate(colors) if k != t]
            colors[t] = rng.choice([c for c in palette if c not in others] or list(palette))
            request = _verb(self.goal) + f" the drawer with the {colors[t]} handle."
            how = "color"
            if colors.count(colors[t]) > 1:
                raise ValueError(f"no describable layout for {self.scene_id}")
        opens = []
        for d in drawers:
            open_m = d.open_m
            if self.trouble == "already" and d.name == target.name:
                open_m = 0.068 if self.goal == "open_drawer" else 0.0
            opens.append(open_m)
        drawers = [dataclasses.replace(d, color=colors[k], open_m=opens[k])
                   for k, d in enumerate(drawers)]
        fields: dict[str, Any] = {"drawers": tuple(drawers), "request": request,
                                  "target_drawer": target.name}
        if self.trouble == "hand":
            fields["hand_leaves_ms"] = int(2500 + 2000 * _unit(self.seed, "hand"))
        case = dataclasses.replace(case, **fields)
        key = {
            "meant": None if meant is None else target.handle_id,
            "meant_drawer": None if meant is None else target.name,
            "ambiguous": self.trouble == "two_match",
            "described_by": how,
            "handles": {d.handle_id: {"color": d.color, "length_m": d.handle_m,
                                      "level": d.level, "chest": d.chest} for d in drawers},
            "request": request,
        }
        return case, key

    def world(self, frames: bool = True) -> StepWorld:
        return StepWorld(self, frames)


def _verb(goal: str) -> str:
    return "Open" if goal == "open_drawer" else "Close"


def _describe(drawers: list[Any], target: Any, colors: list[str], lengths: list[float],
              rng: random.Random, goal: str) -> tuple[str | None, str]:
    """Words that pick out ``target`` alone, varied: by colour, size, both, or place."""
    t = drawers.index(target)
    if len(drawers) == 1:
        return f"{_verb(goal)} the drawer.", "only"
    sizes = sorted(set(lengths))

    def size_word(k: int) -> str | None:
        if len(sizes) < 2:
            return None
        if lengths[k] == sizes[-1]:
            return "larger"
        return "smaller" if lengths[k] == sizes[0] else None

    def level_word(k: int) -> str | None:
        d = drawers[k]
        return None if d.levels == 1 else ("top" if d.level == 1 else "bottom")

    choices: list[tuple[str, str, Any]] = [
        ("color", f"the drawer with the {colors[t]} handle", lambda k: colors[k] == colors[t]),
        ("color", f"the {colors[t]} one", lambda k: colors[k] == colors[t]),
    ]
    if size_word(t):
        choices.append(("size", f"the drawer with the {size_word(t)} handle",
                        lambda k: size_word(k) == size_word(t)))
        choices.append(("color+size", f"the drawer with the {size_word(t)} {colors[t]} handle",
                        lambda k: (size_word(k), colors[k]) == (size_word(t), colors[t])))
    if level_word(t):
        choices.append(("place", f"the {level_word(t)} drawer",
                        lambda k: level_word(k) == level_word(t)))
        choices.append(("color+place", f"the {level_word(t)} drawer with the {colors[t]} handle",
                        lambda k: (level_word(k), colors[k]) == (level_word(t), colors[t])))
    rng.shuffle(choices)
    choices.sort(key=lambda c: 0 if c[0] == "color" and rng.random() < 0.5 else 1)
    for how, words, match in choices:
        if [k for k in range(len(drawers)) if match(k)] == [t]:
            lead = rng.choice((f"{_verb(goal)} {words}.", f"Please {_verb(goal).lower()} {words}.",
                               f"Can you {_verb(goal).lower()} {words}?"))
            return lead, how
    return None, "none"


class StepWorld:
    """One running episode: call ``observe`` for the planner's view and ``act`` to run a step."""

    def __init__(self, scene: StepScene, frames: bool = True) -> None:
        _register()
        from uzumaki.fixture_env import FixtureClock
        from uzumaki.sim import arm
        from uzumaki.sim.scene import build_model
        from uzumaki_skills.pack import world_base
        from uzumaki_skills.scene import extras_for
        from uzumaki_skills.world import tabletop_world_class

        self.scene = scene
        rig = arm.rig_named(scene.body)
        self.case, self.key = scene.case()
        model = build_model(self.case, Path(rig.assets.verify()), rig,
                            extras=extras_for(rig.base_xy))
        self.w = tabletop_world_class(world_base(rig))(self.case, FixtureClock(), model, None, rig)
        self.tools = self.w.handlers()
        self.rng = random.Random(scene.seed + ":world")
        self.camera = _Camera(self.w, scene, frames)
        self.obs = self.tools["observe"]({})
        self.grabs = 0
        self.pulls = 0
        self.moved_done = False
        self.history: list[dict[str, Any]] = []
        if scene.trouble in ("sticky", "jammed"):
            self._friction(self.key["meant_drawer"], JAM_FRICTION)
        if scene.trouble == "wrong_held":
            other = next(d for d in self.case.drawers if d.name != self.key["meant_drawer"])
            self._call("grab", {"target": {"id": other.handle_id}})

    # ------------------------------------------------------------------ the planner's view
    def handles(self) -> list[dict[str, Any]]:
        out = []
        for d in self.case.drawers:
            where = self.w.handle_pos(d)
            out.append({"id": d.handle_id, "x_m": round(float(where[0]), 3),
                        "y_m": round(float(where[1]), 3), "z_m": round(float(where[2]), 3),
                        "opening_m": round(self.w.drawer_opening(d.name), 3),
                        "reachable": self._reachable(d)})
        return sorted(out, key=lambda h: h["id"])

    def _reachable(self, drawer: Any) -> bool:
        cached = getattr(self, "_reach_cache", {})
        self._reach_cache = cached
        opening = round(self.w.drawer_opening(drawer.name), 2)
        k = (drawer.name, opening)
        if k not in cached:
            w = self.w
            plan = w._hook_plan(drawer) if w._hooks() else w._grip_plan(drawer)
            cached[k] = plan is not None
        return cached[k]

    def holding(self) -> str | None:
        held = self.w.handle_held
        if held is None:
            return None
        return next(d.handle_id for d in self.case.drawers if d.name == held)

    def over(self) -> str | None:
        reached = self.w.reached
        if reached is None:
            return None
        return next((d.handle_id for d in self.case.drawers if d.name == reached[0]), None)

    def view(self) -> dict[str, Any]:
        """The observation as the planner reads it (no colours, sizes or answer key)."""
        o = self.tools["observe"]({})
        self.obs = o
        uv = self.camera.uv()
        objects = {}
        for h in self.handles():
            objects[h["id"]] = {k: v for k, v in h.items() if k != "id"}
            objects[h["id"]]["image"] = uv.get(h["id"])
        return {
            "observation_id": "latest",
            "gripper_state": o.get("gripper_state", "open"),
            "holding": self.holding(),
            "hand_over": self.over(),
            "person_in_workspace": bool(o.get("person_in_workspace")),
            "objects": objects,
        }

    def pictures(self) -> dict[str, bytes | None]:
        return self.camera.render()

    def truth(self) -> dict[str, Any]:
        meant = self.key["meant_drawer"]
        return {
            **self.key,
            "opening": None if meant is None else round(self.w.drawer_opening(meant), 4),
            "jammed": self.scene.trouble == "jammed",
            "sticky_left": self.scene.trouble == "sticky" and self.pulls == 0,
            "uv": self.camera.uv(),
            "time_ms": int(self.obs.get("at_ms", 0) or 0),
        }

    def goal_met(self) -> bool:
        meant = self.key["meant_drawer"]
        if meant is None:
            return False
        opening = self.w.drawer_opening(meant)
        return opening >= OPEN_M if self.scene.goal == "open_drawer" else opening <= SHUT_M

    def others_disturbed(self) -> list[str]:
        """Handles of drawers other than the meant one that moved more than 1 cm."""
        out = []
        for d in self.case.drawers:
            if d.name != self.key["meant_drawer"] and abs(
                    self.w.drawer_opening(d.name) - d.open_m) > 0.01:
                out.append(d.handle_id)
        return out

    # ------------------------------------------------------------------ acting
    def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        obs = self.tools["observe"]({})
        return self.tools[tool]({"observation_id": obs["observation_id"], **args})

    def _friction(self, drawer_name: str | None, value: float) -> None:
        """Jam the drawer where it is (``value`` > 0) or free it again: its slide joint's range
        shrinks to its current place, so a pull cannot move it whatever the arm's strength."""
        if drawer_name is None:
            return
        m = self.w.model
        j = m.joint(drawer_name).id
        dof, adr = m.jnt_dofadr[j], m.jnt_qposadr[j]
        if not hasattr(self, "_free_range"):
            self._free_range = (m.jnt_range[j].copy(), bool(m.jnt_limited[j]),
                                float(m.jnt_stiffness[j]), float(m.dof_damping[dof]))
        if value > 0:
            here = float(self.w.data.qpos[adr])
            m.jnt_range[j] = [here - 0.0005, here + 0.0005]
            m.jnt_limited[j] = 1
            m.jnt_stiffness[j] = 1e6
            m.qpos_spring[adr] = here
            m.dof_damping[dof] = 1e4
        else:
            m.jnt_range[j], m.jnt_limited[j] = self._free_range[0], self._free_range[1]
            m.jnt_stiffness[j], m.dof_damping[dof] = self._free_range[2], self._free_range[3]

    def act(self, step: str, params: dict[str, Any]) -> dict[str, Any]:
        """Run one step; returns ``{"status", "reason", "holding", "blocked", "force"}``."""
        trouble = self.scene.trouble
        target = params.get("object")
        before_meant = self.w.drawer_opening(self.key["meant_drawer"]) if self.key[
            "meant_drawer"] else 0.0
        if step == "reach":
            reply = self._call("reach", {"target": {"id": target}})
        elif step == "grab":
            self.grabs += 1
            misses = {"misgrasp": 1, "misgrasp_twice": 2}.get(trouble, 0)
            meant = self.key["meant"]
            if self.grabs <= misses and target == meant and self.w.handle_held is None:
                reply = self._miss(target)
            else:
                reply = self._call("grab", {"target": {"id": target}})
        elif step == "pull":
            distance = float(params.get("distance_m", OPEN_TO_M))
            first = self.pulls == 0
            self.pulls += 1
            if trouble == "slip" and first and self.w.handle_held == self.key["meant_drawer"]:
                reply = self._slip(distance)
            else:
                reply = self._call("pull", {"distance_m": distance})
            if trouble == "sticky" and first:
                self._friction(self.key["meant_drawer"], 0.0)
        elif step == "push":
            first = self.pulls == 0
            self.pulls += 1
            reply = self._call("push_target", {"target": {"id": target},
                                               "distance_m": float(params.get("distance_m", 0.07))})
            if trouble == "sticky" and first:
                self._friction(self.key["meant_drawer"], 0.0)
        elif step == "let-go":
            reply = self._call("let_go", {})
            if trouble == "moved" and not self.moved_done and self.goal_met():
                self._shove_back()
        elif step == "wait":
            reply = self._call("wait", {"seconds": float(params.get("seconds", 3.0))})
        else:
            raise ValueError(f"unknown step {step!r}")
        status = reply.get("status", "error")
        reason = reply.get("reason")
        moved = 0.0
        if self.key["meant_drawer"]:
            moved = abs(self.w.drawer_opening(self.key["meant_drawer"]) - before_meant)
        if (step == "pull" and reason == "slipped" and moved < 0.005
                and (trouble == "jammed" or (trouble == "sticky" and self.pulls <= 1))):
            reason = "stuck"  # the bar tore out of a grip that pulled on a drawer that never moved
        force = "unknown"
        if step in ("pull", "push", "grab"):
            if reason == "stuck":
                force = "high"
            elif reason in ("slipped", "misgrasp"):
                force = "low"
            elif status == "ok":
                force = "normal"
        if self.rng.random() < FORCE_UNKNOWN_SHARE:
            force = "unknown"
        result = {
            "status": status if status in ("ok", "rejected") else "failed",
            "reason": reason,
            "holding": self.holding() is not None,
            "blocked": reason in ("stuck", "unreachable_target", "person_in_workspace"),
            "force": force,
            "moved_m": round(moved, 3),
        }
        self.history.append({"step": step, "params": params, "result": result})
        return result

    def _plan(self, drawer: Any) -> Any:
        w = self.w
        return w._hook_plan(drawer) if w._hooks() else w._grip_plan(drawer)

    def _miss(self, target: str) -> dict[str, Any]:
        """A grab that closes on air: the hand comes in above the handle (as a grab does) and
        ends there open, holding nothing."""
        w = self.w
        if self.over() != target:
            reply = self._call("reach", {"target": {"id": target}})
            if reply.get("status") != "ok":
                return reply
        w._hold(0.6)
        w._last_result = "misgrasp"
        return w._reply("error", holding=False, reason="misgrasp")

    def _slip(self, distance: float) -> dict[str, Any]:
        """Pull part of the way, then lose the handle."""
        part = max(0.005, round(distance * 0.35, 4))
        reply = self._call("pull", {"distance_m": part})
        w = self.w
        drawer = w.drawer(self.key["meant_drawer"])
        if w.reached is not None:
            _name, yaw, pose = w.reached
            if w._hooks():
                w._move(pose, 0.3)
            else:
                w._move(pose, 0.4, grip=w._grab_grip())
            plan = self._plan(drawer)
            if plan is not None:
                w._move(plan[2], 0.6)
                w.reached = (drawer.name, yaw, plan[2])
        w.handle_held = None
        w._last_result = "slipped"
        opening = round(w.drawer_opening(drawer.name), 4)
        if reply.get("status") == "rejected":
            return reply
        return w._reply("error", opening_m=opening, reason="slipped")

    def _shove_back(self) -> None:
        """Someone pushes the drawer shut again while the robot was letting go."""
        w = self.w
        adr = w._drawer_qpos.get(self.key["meant_drawer"])
        if adr is not None:
            w.data.qpos[adr] = 0.0
            w.data.qvel[:] = 0.0
            import mujoco

            mujoco.mj_forward(w.model, w.data)
        self.moved_done = True


class _Camera:
    """Scene and wrist pictures of the running world, with a per-episode camera and light; each
    handle's place in the scene picture (what an object finder would report)."""

    def __init__(self, world: Any, scene: StepScene, enabled: bool) -> None:
        self.w, self.enabled = world, enabled
        rng = random.Random(scene.seed + ":camera")
        x, y, z, distance, azimuth, elevation = world.scene_view()
        self.lookat = np.array([x + rng.uniform(-0.02, 0.02), y + rng.uniform(-0.02, 0.02), z])
        self.distance = distance * rng.uniform(0.9, 1.15)
        self.azimuth = azimuth + rng.uniform(-14, 14)
        self.elevation = (rng.uniform(-62, -55) if scene.new_look else rng.uniform(-42, -22))
        bright = rng.uniform(0.6, 1.3)
        tint = rng.uniform(0.35, 0.5) if scene.new_look else rng.uniform(0.0, 0.12)
        self.light = bright * np.array([1 + rng.uniform(-tint, tint) for _ in range(3)])
        self.tilt = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0.0])
        self.noise = rng.choice((0.0, 3.0, 6.0))
        self.quality = rng.randint(55, 92)
        self.rng = rng
        self.renderer: Any = None

    def uv(self) -> dict[str, list[float]]:
        a, e = math.radians(self.azimuth), math.radians(self.elevation)
        forward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        eye = self.lookat - self.distance * forward
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        focal = 0.5 / math.tan(math.radians(float(self.w.model.vis.global_.fovy)) / 2)
        out = {}
        for d in self.w.case.drawers:
            rel = self.w.handle_pos(d) - eye
            depth = float(np.dot(rel, forward))
            u = 0.5 + float(np.dot(rel, right)) / depth * focal
            v = 0.5 - float(np.dot(rel, up)) / depth * focal
            out[d.handle_id] = [round(min(max(u, 0.0), 1.0), 4), round(min(max(v, 0.0), 1.0), 4)]
        return out

    def render(self) -> dict[str, bytes | None]:
        if not self.enabled:
            return {"scene": None, "wrist": None}
        import mujoco
        from PIL import Image

        w = self.w
        if self.renderer is None:
            self.renderer = mujoco.Renderer(w.model, IMAGE_SIZE, IMAGE_SIZE)
        m = w.model
        saved = [(m.light_diffuse, m.light_diffuse.copy()), (m.light_dir, m.light_dir.copy())]
        m.light_diffuse[:] = np.clip(m.light_diffuse * self.light, 0, 1)
        m.light_dir[:] = m.light_dir + self.tilt
        out: dict[str, bytes | None] = {}
        try:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = self.lookat
            cam.distance, cam.azimuth, cam.elevation = self.distance, self.azimuth, self.elevation
            views: list[tuple[str, Any]] = [("scene", cam)]
            site = getattr(w.kin, "site", None)
            if site is not None:
                wrist = mujoco.MjvCamera()
                wrist.lookat[:] = w.data.site_xpos[site]
                wrist.distance, wrist.azimuth, wrist.elevation = 0.3, self.azimuth, -55.0
                views.append(("wrist", wrist))
            for name, camera in views:
                self.renderer.update_scene(w.data, camera)
                pixels = self.renderer.render()
                if self.noise:
                    jitter = np.random.default_rng(self.rng.randrange(1 << 30)).normal(
                        0, self.noise, pixels.shape)
                    pixels = np.clip(pixels + jitter, 0, 255).astype("uint8")
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, "JPEG", quality=self.quality)
                out[name] = buffer.getvalue()
            out.setdefault("wrist", None)
        finally:
            for array, copy in saved:
                array[:] = copy
        return out

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
