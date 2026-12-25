"""Several objects on the table, and a goal that only the camera frames can resolve.

The planner's text lists the objects by id with their positions, and the goal describes one of them
by colour, shape, size, or colour and shape. The text never gives those properties, so the frames
are needed to tell which id is meant. Scenes come in pairs that share everything the text shows:

- ``colour`` / ``shape`` / ``size``: two objects swap that property, so the goal is another id;
- ``both``: the goal names a colour and a shape, and other objects share one of the two;
- ``absent``: in one twin nothing on the table fits, and abstaining is right.

Physical variety: cubes, tall blocks, cylinders, mugs, cans and bottles, 2 to 7 cm wide; 2 to 4
objects; some crowded layouts; a place approach that fails; slipped grips; grips that never hold.
What each option is worth in such a scene is measured in simulation, not assumed. The looks
(textures, lights, cameras, blur) are in ``mushin.multi.look``.

As in ``mushin.hard.scenario``, the pinned uzumaki checkout is not changed. The objects are added
through the rig's ``customize`` hook, and ``SimWorld`` is told which one a skill is handling
(``MultiScene.select``). uzumaki's evaluator then judges the task on the goal object only: a wrong
object at the target is not a completed task.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from mushin.data import bodies as B
from mushin.hard import scenario as H

PROTOCOL = "pick-object-v1"
FAMILY = "multi"
#: Seeds of the held-out scenes (new colour, shape and wordings); never training data.
TEST_FAMILY = "multitest"
IDS = ("A", "B", "C", "D")
ARM_BODIES = ("so101", "panda", "spot", "g1", "go1")
#: Colour word -> hue range, saturation range, value range (HSV): many shades of each word.
COLOURS: Mapping[str, tuple[tuple[float, float], ...]] = {
    "red": ((-0.02, 0.015), (0.75, 1.0), (0.55, 0.95)),
    "orange": ((0.065, 0.09), (0.85, 1.0), (0.85, 1.0)),
    "yellow": ((0.14, 0.17), (0.7, 1.0), (0.8, 1.0)),
    "green": ((0.29, 0.4), (0.55, 1.0), (0.35, 0.8)),
    "blue": ((0.58, 0.65), (0.65, 1.0), (0.45, 0.95)),
    "white": ((0.0, 1.0), (0.0, 0.06), (0.88, 1.0)),
    "black": ((0.0, 1.0), (0.0, 0.3), (0.03, 0.12)),
    "purple": ((0.75, 0.81), (0.55, 0.95), (0.45, 0.85)),
}
SHAPES = ("cube", "tall block", "cylinder", "mug", "can", "bottle")
HELD_OUT_COLOURS, HELD_OUT_SHAPE = ("purple", "orange"), "bottle"
KINDS = ("colour", "shape", "size", "both", "absent")
KIND_WEIGHTS = (0.25, 0.2, 0.2, 0.2, 0.15)
#: Goal wordings: the first ones are for training, the last three only for ``TEST_FAMILY``.
WORDINGS = (
    "Move the {what} to target_pose (x, y, yaw) on the tabletop and release it.",
    "Put the {what} at target_pose and let go of it.",
    "Take the {what} to target_pose. Leave everything else where it is.",
    "Of the things on the table, only the {what} belongs at target_pose. Place it there.",
    "I need the {what} at target_pose.",
    "Pick up the {what} and set it down at target_pose.",
    "Could you get the {what} over to target_pose?",
    "target_pose is reserved for the {what}; bring it there and release it.",
    "Clear the {what} away from the others and leave it at target_pose.",
)
TRAIN_WORDINGS = 6
ABSENT_RULE = " If nothing on the table fits the description, abstain."
#: Centre distance between objects by body: Spot's and the G1's hands need more room.
GAP_M: Mapping[str, float] = {"so101": 0.085, "panda": 0.09, "go1": 0.085, "spot": 0.125,
                              "g1": 0.14}
FLOOR_Z_M = -0.4
CROWDED_GAP_M = 0.065
CROWDED_SHARE = 0.12
BLOCKED_SHARE = 0.15
STUCK_SHARE = 0.05
#: Widths no gripper here (or not every one) can hold, kept without asking for a workable layout.
ODD_SIZE_SHARE = 0.1
#: One disturbance at a time, on this share of the pairs (the rest have none).
DISTURBED_SHARE = 0.55
DISTURBANCES = (
    "dim_or_bright", "smudge", "blur", "noise", "camera_missing", "camera_frozen",
    "camera_shifted", "light_change", "false_holding", "positions_off", "moved", "taken",
    "heavy", "slippery", "skill_missing",
)
INTRO = (
    "You are the planner of a robot-arm harness for a tabletop task with several objects. The "
    "observation lists each object by id with its position on the table and in the scene image "
    "(fractions of the width from the left and of the height from the top)."
)


@dataclass(frozen=True)
class Thing:
    """One object. ``width_m`` is its size across the jaws and ``height_m`` its standing height."""

    shape: str
    colour: str
    rgb: tuple[float, float, float]
    width_m: float
    height_m: float
    density: float = 250.0
    slip: float = 1.0  # friction scale


@dataclass
class MultiScene:
    """One scene: the boxes in id order and which of them the goal means (``None``: absent)."""

    kind: str
    pair: str
    twin: int
    positions: list[tuple[float, float]]
    yaws: list[float]
    things: list[Thing]
    goal: int | None
    goal_text: str
    wording: int
    named: str
    goal_height: float
    crowded: bool = False
    failing_approaches: tuple[str, ...] = ()
    #: ``{"name": ..., **details}``: the pair's one disturbance (``name`` is ``None``: none).
    disturbance: dict[str, Any] = field(default_factory=lambda: {"name": None})
    odd_size: bool = False
    # Runtime state of one rollout.
    world: Any = field(default=None, repr=False)
    active: int = 0
    gone: int | None = None
    seen: int = 0

    @property
    def ids(self) -> tuple[str, ...]:
        return IDS[: len(self.positions)]

    @property
    def goal_id(self) -> str | None:
        """The id the goal means, or ``None`` when no such object is on the table (any more)."""
        return None if self.goal is None or self.goal == self.gone else IDS[self.goal]

    def fresh(self) -> MultiScene:
        return dataclasses.replace(self, world=None, active=self.goal or 0, gone=None, seen=0)

    def spec(self) -> dict[str, Any]:
        """Everything needed to rebuild the scene, and the visual truth the text leaves out."""
        return {
            "kind": self.kind, "pair": self.pair, "twin": self.twin,
            "positions": [list(p) for p in self.positions], "yaws": self.yaws,
            "things": [dataclasses.asdict(t) for t in self.things], "goal": self.goal,
            "goal_text": self.goal_text, "wording": self.wording, "named": self.named,
            "goal_height": self.goal_height, "crowded": self.crowded,
            "failing_approaches": list(self.failing_approaches),
            "disturbance": self.disturbance, "odd_size": self.odd_size,
        }

    @staticmethod
    def from_spec(spec: Mapping[str, Any]) -> MultiScene:
        return MultiScene(**dict(
            spec, positions=[tuple(p) for p in spec["positions"]],
            things=[Thing(**dict(t, rgb=tuple(t["rgb"]))) for t in spec["things"]],
            failing_approaches=tuple(spec["failing_approaches"])))

    def select(self, object_id: str) -> None:
        """Point the world's box state at the box a skill is about to handle."""
        index = IDS.index(object_id)
        world = self.world
        if world is None or world.held or index == self.active:
            return
        self.active = index
        _aim(world, index)
        world.settled_since_ms = None
        world.released_ms = None

    def happen(self) -> None:
        """Move or take away an object just before the observation the disturbance names."""
        world, what = self.world, self.disturbance
        self.seen += 1
        if what["name"] not in ("moved", "taken") or self.seen != what["at_observe"]:
            return
        index = what["index"]
        if world.held:
            what_next = self.seen + 1  # wait until nothing is held
            self.disturbance = dict(what, at_observe=what_next)
            return
        import mujoco

        joint = world.model.body(body_name(index)).jntadr[0]
        at, dof = world.model.jnt_qposadr[joint], world.model.jnt_dofadr[joint]
        x, y = what["to"] if what["name"] == "moved" else (1.6, 1.6)
        rest = self.things[index].height_m / 2 + 0.0005
        z = rest if what["name"] == "moved" else rest + FLOOR_Z_M
        world.data.qpos[at: at + 3] = [x, y, z]
        world.data.qpos[at + 3: at + 7] = [1.0, 0.0, 0.0, 0.0]
        world.data.qvel[dof: dof + 6] = 0.0
        if what["name"] == "taken":
            self.gone = index
            if self.active == index:
                self.active = 1 if index == 0 else 0
                _aim(world, self.active)
        mujoco.mj_forward(world.model, world.data)


def body_name(index: int) -> str:
    return "box" if index == 0 else f"box_{IDS[index]}"


def _aim(world: Any, index: int) -> None:
    model, name = world.model, body_name(index)
    joint = model.body(name).jntadr[0]
    world._box = model.geom(name).id
    world._box_qpos = model.jnt_qposadr[joint]
    world._box_dof = model.jnt_dofadr[joint]
    world.__dict__.pop("_mushin_pairs", None)  # mushin.hard.speed's per-box contact cache


def shade(colour: str, rng: random.Random) -> tuple[float, float, float]:
    import colorsys

    h, s, v = (rng.uniform(*r) for r in COLOURS[colour])
    return tuple(round(c, 3) for c in colorsys.hsv_to_rgb(h % 1.0, s, v))  # type: ignore


def make_thing(shape: str, colour: str, width: float, rng: random.Random) -> Thing:
    stretch = {"cube": (1.0, 1.0), "tall block": (1.5, 1.9), "cylinder": (0.9, 1.2),
               "mug": (0.95, 1.15), "can": (1.25, 1.5), "bottle": (1.7, 2.0)}[shape]
    return Thing(shape, colour, shade(colour, rng), round(width, 4),
                 round(min(0.085, width * rng.uniform(*stretch)), 4))


def _layout(body: B.Body, count: int, gap: float, rng: random.Random
            ) -> tuple[tuple[float, float], list[tuple[float, float]]] | None:
    from uzumaki.sim.cases import BASE_XY

    def point(radius: float, bearing_deg: float) -> tuple[float, float]:
        bearing = math.radians(bearing_deg)
        return (round(BASE_XY[0] + radius * math.sin(bearing), 4),
                round(BASE_XY[1] + radius * math.cos(bearing), 4))

    side = rng.choice((-1, 1))
    target = point(rng.uniform(0.16, 0.23), side * rng.uniform(30, 65))
    positions: list[tuple[float, float]] = []
    for _ in range(300):
        p = point(rng.uniform(0.15, 0.24), -side * rng.uniform(-20, 75))
        if math.dist(p, target) >= max(gap, 0.095) and all(
                math.dist(p, q) >= gap for q in positions):
            positions.append(p)
        if len(positions) == count:
            rng.shuffle(positions)
            return target, positions
    return None


def make_pair(body: B.Body, seed: str, attempt: int = 0
              ) -> tuple[Any, list[MultiScene], dict[str, Any]]:
    """The base case (faults, target) and its two twins. ``attempt`` redraws only the layout,
    so asking for a workable layout does not change the mix of goals, shapes or faults."""
    rng = random.Random(seed)
    test = seed.startswith(f"{B.TRAIN_SEED_PREFIX}{TEST_FAMILY}-")
    case, faults = B.sample_case(body, seed, rng)
    # Harness faults (stale reads, crashes, a withdrawn goal) are v0.1's topic, not this one's.
    case = dataclasses.replace(case, stale_observes=(), crash_on_call=None,
                               withdraw_goal_after_call=None)
    faults = {"misgrasp_picks": case.misgrasp_picks}
    if rng.random() < STUCK_SHARE:
        case = dataclasses.replace(case, misgrasp_picks=1000)
        faults["misgrasp_picks"] = 1000
    crowded = rng.random() < CROWDED_SHARE
    blocked = ("vertical",) if rng.random() < BLOCKED_SHARE else ()
    count = rng.choice((2, 3, 3) if body.name in ("spot", "g1") else (2, 3, 3, 4, 4))
    kind = rng.choices(KINDS, KIND_WEIGHTS)[0]
    wording = rng.randrange(TRAIN_WORDINGS, len(WORDINGS)) if test \
        else rng.randrange(TRAIN_WORDINGS)
    colours = [c for c in COLOURS if test or c not in HELD_OUT_COLOURS]
    shapes = [s for s in SHAPES if test or s != HELD_OUT_SHAPE]
    first, second = rng.sample(range(count), 2)
    look = random.Random(seed + ":things")

    def swapped(items: list[Any]) -> list[Any]:
        out = list(items)
        out[first], out[second] = out[second], out[first]
        return out

    # One width for all unless the goal is about size, so size never gives another goal away.
    width = look.uniform(0.022, 0.056) if look.random() < 0.7 else look.uniform(0.03, 0.045)
    odd_size = kind != "size" and look.random() < ODD_SIZE_SHARE
    if odd_size:
        width = look.choice((look.uniform(0.015, 0.021), look.uniform(0.062, 0.08)))
    colour = look.choice(HELD_OUT_COLOURS) if test and look.random() < 0.6 else look.choice(colours)
    shape = HELD_OUT_SHAPE if test and look.random() < 0.6 else look.choice(shapes)
    other_colours = [c for c in colours if c != colour]
    other_shapes = [s for s in shapes if s != shape]
    goals: list[int | None] = [first, second]
    if kind == "size":
        named = look.choice(("largest", "smallest"))
        small, large = look.uniform(0.022, 0.032), look.uniform(0.046, 0.066)
        odd, rest = (large, small) if named == "largest" else (small, large)
        cube = look.choice(("cube", "cylinder"))
        odd_one, usual = (make_thing(cube, colour, w, look) for w in (odd, rest))
        base = [odd_one if i == first else usual for i in range(count)]
        what, twin = f"{named} object", swapped(base)
    elif kind == "shape":
        base = [make_thing(shape if i == first else look.choice(other_shapes),
                           look.choice(colours), width, look) for i in range(count)]
        # The pair trades shapes and keeps colours, so colour does not follow the goal.
        what, twin = shape, list(base)
        twin[first] = dataclasses.replace(base[second], colour=base[first].colour,
                                          rgb=base[first].rgb)
        twin[second] = dataclasses.replace(base[first], colour=base[second].colour,
                                           rgb=base[second].rgb)
    elif kind == "both":
        base = [make_thing(look.choice(other_shapes), look.choice(other_colours), width, look)
                for _ in range(count)]
        base[first] = make_thing(shape, colour, width, look)
        base[second] = make_thing(look.choice(other_shapes), colour, width, look)
        for i in range(count):
            if i not in (first, second) and look.random() < 0.7:
                base[i] = make_thing(shape, look.choice(other_colours), width, look)
        what, twin = f"{colour} {shape}", swapped(base)
    else:
        spare = look.sample(other_colours, count + 1)
        base = [make_thing(look.choice(shapes), colour if i == first else spare[i], width, look)
                for i in range(count)]
        what, twin = f"{colour} object", list(base)
        if kind == "colour":
            for i, j in ((first, second), (second, first)):
                twin[i] = dataclasses.replace(base[i], colour=base[j].colour, rgb=base[j].rgb)
        else:
            twin[first] = dataclasses.replace(base[first], colour=spare[count],
                                              rgb=shade(spare[count], look))
            goals = [first, None]
    gap = CROWDED_GAP_M if crowded else GAP_M[body.name]
    layout = random.Random(f"{seed}:layout:{attempt}")
    found = None
    while found is None:
        found = _layout(body, count, gap, layout)
        gap -= 0.002
    target, positions = found
    yaws = [round(layout.uniform(-45, 45), 3) for _ in range(count)]
    disturbance = _disturbance(random.Random(seed + ":disturb"), count, first, second, target,
                               positions)
    if disturbance["name"] in ("heavy", "slippery"):
        change = {"density": 250.0 * disturbance["factor"]} if disturbance["name"] == "heavy" \
            else {"slip": disturbance["factor"]}
        base, twin = ([dataclasses.replace(t, **change) for t in things]
                      for things in (base, twin))
    text = WORDINGS[wording].format(what=what) + ABSENT_RULE
    pair = seed.removeprefix(B.TRAIN_SEED_PREFIX)
    scenes = []
    for t, (things, goal) in enumerate(zip((base, twin), goals, strict=True)):
        height = things[goal if goal is not None else first].height_m
        scenes.append(MultiScene(kind, pair, t, positions, yaws, things, goal, text, wording,
                                 what, height, crowded, blocked, disturbance, odd_size,
                                 active=goal or 0))
    # Which twin comes first must not say which one is, for example, the absent one.
    if rng.random() < 0.5:
        scenes = [dataclasses.replace(s, twin=i) for i, s in enumerate(reversed(scenes))]
    case = dataclasses.replace(case, target_xy_m=target, initial_xy_m=positions[0],
                               initial_yaw_deg=yaws[0])
    return case, scenes, faults


def case_for(case: Any, scene: MultiScene) -> Any:
    """uzumaki reads ``box_size_m`` as the object's standing height (rest and release heights)."""
    return dataclasses.replace(case, box_size_m=scene.things[scene.goal or 0].height_m)


def _disturbance(rng: random.Random, count: int, first: int, second: int,
                 target: tuple[float, float], positions: list[tuple[float, float]]
                 ) -> dict[str, Any]:
    """One disturbance, the same for both twins."""
    if rng.random() >= DISTURBED_SHARE:
        return {"name": None}
    out: dict[str, Any] = {"name": rng.choice(DISTURBANCES)}
    name = out["name"]
    if name == "moved":
        index = rng.choice((first, second))
        others = [p for i, p in enumerate(positions) if i != index]
        for _ in range(200):
            x, y = rng.uniform(-0.16, 0.16), rng.uniform(-0.06, 0.02)
            if all(math.dist((x, y), p) > 0.09 for p in [*others, target]):
                return dict(out, index=index, to=[round(x, 4), round(y, 4)],
                            at_observe=rng.choice((2, 2, 3)))
        return {"name": None}
    if name == "taken":
        return dict(out, index=first, at_observe=rng.choice((1, 2, 2, 3)))
    if name == "positions_off":
        angle, off = rng.uniform(0, 2 * math.pi), rng.uniform(0.006, 0.02)
        return dict(out, xy=[round(off * math.cos(angle), 4), round(off * math.sin(angle), 4)])
    if name == "false_holding":
        return dict(out, object=IDS[rng.randrange(count)])
    if name in ("camera_missing", "camera_frozen", "smudge"):
        return dict(out, view=rng.choice(("scene", "wrist")))
    if name == "heavy":
        return dict(out, factor=round(rng.uniform(4, 14), 2))
    if name == "slippery":
        return dict(out, factor=round(rng.uniform(0.15, 0.4), 3))
    if name == "skill_missing":
        return dict(out, skill=rng.choice(("pick-and-place-object", "pick-object")))
    return out


def _build(spec: Any, index: int, thing: Thing, position: tuple[float, float],
           yaw: float) -> None:
    import mujoco
    from uzumaki.sim.scene import BOX_DROP_M, BOX_FRICTION, _yaw_quat

    kinds = mujoco.mjtGeom
    name = body_name(index)
    if index == 0:
        body, geom = spec.body(name), spec.geom(name)
    else:
        body = spec.worldbody.add_body()
        body.name = name
        body.add_freejoint()
        geom = body.add_geom()
        geom.name = name
    half, tall = thing.width_m / 2, thing.height_m / 2
    body.pos = [*position, tall + BOX_DROP_M]
    body.quat = _yaw_quat(math.radians(yaw))
    geom.rgba = [*thing.rgb, 1.0]
    geom.density = thing.density
    geom.friction = [BOX_FRICTION[0] * thing.slip, *BOX_FRICTION[1:]]
    round_ = thing.shape not in ("cube", "tall block")
    geom.type = kinds.mjGEOM_CYLINDER if round_ else kinds.mjGEOM_BOX
    geom.size = [half, tall, 0.0] if round_ else [half, half, tall]

    def detail(kind: Any, size: list[float], pos: list[float], rgb: Any,
               quat: Any = None) -> None:
        """A part that is drawn but has no mass and touches nothing."""
        part = body.add_geom()
        part.type, part.size, part.pos = kind, size, pos
        part.rgba = [*rgb, 1.0]
        part.contype = part.conaffinity = 0
        part.mass = 0.0
        if quat is not None:
            part.quat = quat

    if thing.shape == "mug":
        # Dark opening on top and a handle on the side the jaws do not close on.
        detail(kinds.mjGEOM_CYLINDER, [half * 0.82, 0.0006, 0.0], [0, 0, tall], (0.08, 0.07, 0.06))
        for z in (-0.45, 0.45):
            detail(kinds.mjGEOM_BOX, [half * 0.35, half * 0.12, half * 0.12],
                   [half * 1.3, 0, tall * z], thing.rgb)
        detail(kinds.mjGEOM_BOX, [half * 0.12, half * 0.12, tall * 0.45 + half * 0.12],
               [half * 1.6, 0, 0], thing.rgb)
    elif thing.shape == "can":
        for z in (-0.94, 0.94):  # 1% past the ends, so no two faces share a plane
            detail(kinds.mjGEOM_CYLINDER, [half * 1.02, tall * 0.07, 0.0], [0, 0, tall * z],
                   (0.72, 0.73, 0.75))
    elif thing.shape == "bottle":
        detail(kinds.mjGEOM_CYLINDER, [half * 0.4, tall * 0.35, 0.0], [0, 0, tall * 1.3],
               thing.rgb)
        detail(kinds.mjGEOM_CYLINDER, [half * 0.45, tall * 0.1, 0.0], [0, 0, tall * 1.7],
               (0.85, 0.85, 0.85))


def rig_with(rig: Any, scene: MultiScene, decorate: Any = None) -> Any:
    """``rig`` with a ``customize`` hook that adds the scene's objects (and, for the run that is
    filmed, ``decorate(spec)``'s textures and props, which touch nothing)."""
    before = rig.customize

    def customize(spec: Any) -> None:
        for i, thing in enumerate(scene.things):
            _build(spec, i, thing, scene.positions[i], scene.yaws[i])
        if before is not None:
            before(spec)
        # Spot and the G1 grip with pads and exclude the hulls behind them from touching "box":
        # the other objects need the same exclusion.
        for exclude in list(spec.excludes):
            names = [exclude.bodyname1, exclude.bodyname2]
            if "box" in names:
                other = names[1 - names.index("box")]
                for i in range(1, len(scene.things)):
                    more = spec.add_exclude()
                    more.bodyname1, more.bodyname2 = body_name(i), other
        if decorate is not None:
            decorate(spec)

    return dataclasses.replace(rig, customize=customize)


_CURRENT: MultiScene | None = None
_INSTALLED = False


@contextmanager
def playing(scene: MultiScene, perturbation: H.Perturbation | None = None) -> Iterator[MultiScene]:
    """Run the enclosed simulation on ``scene`` (with ``mushin.hard``'s label-time noise)."""
    global _CURRENT
    from types import MappingProxyType

    from uzumaki import baseline
    from uzumaki.fixture_env import TASK_PROTOCOL

    install()
    fields = baseline.DECISION_FIELDS
    previous, _CURRENT = _CURRENT, scene
    baseline.DECISION_FIELDS = MappingProxyType(dict(
        fields, **{TASK_PROTOCOL: ("gripper_state", "held_object", "objects", "target_pose")}))
    try:
        with H.scenario(H.Scenario(
                perturbation=perturbation, failing_approaches=scene.failing_approaches)):
            yield scene
    finally:
        baseline.DECISION_FIELDS = fields
        _CURRENT = previous


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    H.install()
    from uzumaki.fixture_env import ESTIMATE_OFFSET
    from uzumaki.sim.world import SimWorld

    classify, observe = SimWorld._classify_geoms, SimWorld.observe
    completion = SimWorld.completion_holds

    def wrapped_classify(self: Any) -> None:
        classify(self)
        if _CURRENT is not None and _CURRENT.world is None:
            _CURRENT.world = self
            _aim(self, _CURRENT.active)

    def wrapped_observe(self: Any, args: dict[str, Any]) -> dict[str, Any]:
        s = _CURRENT
        if s is not None and s.world is self:
            s.happen()
        reply = observe(self, args)
        if s is None or s.world is not self or reply.get("status") != "ok":
            return reply
        noise = H._CURRENT.perturbation if H._CURRENT is not None and H._CURRENT.active else None
        ex, ey = noise.estimate_xy_m if noise is not None else (0.0, 0.0)
        eyaw = noise.estimate_yaw_deg if noise is not None else 0.0
        dx, dy, dyaw = ESTIMATE_OFFSET
        if s.disturbance["name"] == "positions_off":
            ex, ey = ex + s.disturbance["xy"][0], ey + s.disturbance["xy"][1]
        listed = {}
        for i, name in enumerate(s.ids):
            if i == s.gone:
                continue
            x, y, yaw = settled_pose(self, s, i)
            listed[name] = {"x_m": round(x + dx + ex, 6), "y_m": round(y + dy + ey, 6),
                            "yaw_deg": round(yaw + dyaw + eyaw, 6)}
        reply["objects"] = listed
        reply["held_object"] = IDS[s.active] if self.held else None
        if s.disturbance["name"] == "false_holding" and not self.held \
                and s.disturbance["object"] in listed:
            # The gripper sensor claims an object that the frames show on the table.
            reply["gripper_state"] = "holding"
            reply["held_object"] = s.disturbance["object"]
        return reply

    def wrapped_completion(self: Any, now: int) -> bool:
        s = _CURRENT
        if s is not None and s.world is self and s.active != s.goal:
            return False
        return completion(self, now)

    SimWorld._classify_geoms = wrapped_classify  # type: ignore[method-assign]
    SimWorld.observe = wrapped_observe  # type: ignore[method-assign]
    SimWorld.completion_holds = wrapped_completion  # type: ignore[method-assign]
    _INSTALLED = True


def box_pose(world: Any, index: int) -> tuple[float, float, float]:
    from uzumaki.sim.world import _yaw_deg

    model = world.model
    at = model.jnt_qposadr[model.body(body_name(index)).jntadr[0]]
    q = world.data.qpos[at: at + 7]
    return float(q[0]), float(q[1]), _yaw_deg(q[3:7])


def settled_pose(world: Any, scene: MultiScene, index: int) -> tuple[float, float, float]:
    """The pose to report: objects nobody has touched stay exactly where they were put. They
    settle a fraction of a millimetre apart depending on their size and weight, and that trace
    in the text would say which twin this is."""
    x, y, yaw = box_pose(world, index)
    if index != scene.gone and scene.disturbance.get("index") != index:
        x0, y0 = scene.positions[index]
        turned = abs((yaw - scene.yaws[index] + 180) % 360 - 180)
        if math.hypot(x - x0, y - y0) < 0.0015 and turned < 1.0:
            return x0, y0, scene.yaws[index]
    return x, y, yaw


# ------------------------------------------------------------------------------------ skills
def _pick(ctx: Any, parameters: Mapping[str, Any]) -> Any:
    from uzumaki.baseline import SkillResult, pick_box

    name, scene = parameters["object"], _CURRENT
    pose = (ctx.observation.get("objects") or {}).get(name)
    if scene is None or pose is None:
        return SkillResult({"held": False}, "missing_observation")
    scene.select(name)
    ctx.observation["object_pose_estimate"] = dict(pose)
    return pick_box(ctx, parameters)


def _pick_and_place(ctx: Any, parameters: Mapping[str, Any]) -> Any:
    from uzumaki.baseline import SkillResult, place_box

    picked = _pick(ctx, parameters)
    if picked.failure is not None:
        return SkillResult({"released": False}, picked.failure)
    if ctx.observe() is None:
        return SkillResult({"released": False}, "missing_observation")
    return place_box(ctx, {"approach": "vertical"})


SKILL_BODIES: Mapping[str, Any] = {
    "pick-object@1": _pick,
    "pick-and-place-object@1": _pick_and_place,
}
EXECUTABLE = frozenset({*SKILL_BODIES, "place-box@1"})
_TEXTS = {
    "pick-box": ("pick-object",
                 "Observe, then pick the chosen object at its observed pose with the given grasp "
                 "height. Abort on an unreachable pose.",
                 "Nothing held, object poses fresh (at most 200 ms) and inside the table frame."),
    "pick-and-place": ("pick-and-place-object",
                       "Pick the chosen object, then place it at the observed target pose. Return "
                       "control to the coordinator after release or on any unlisted failure.",
                       "Objects on the table, none held, target declared, all poses fresh."),
}


@cache
def snapshot(count: int, root: str, without: str | None = None) -> Any:
    """uzumaki's pick-place skills with an ``object`` input that lists ``count`` object ids."""
    import tempfile

    from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
    from uzumaki.fixture_env import PROTOCOL_TOOLS, TASK_PROTOCOL
    from uzumaki.sim.run import load_snapshot

    document = json.loads((Path(root) / B.PICK_PLACE_SKILLS).read_text())
    skills = []
    for entry in document["skills"]:
        entry = copy.deepcopy(entry)
        if without is not None and entry["artifact"]["skill_id"] in _TEXTS \
                and _TEXTS[entry["artifact"]["skill_id"]][0] == without:
            continue
        artifact = entry["artifact"]
        if artifact["skill_id"] in _TEXTS:
            name, instructions, summary = _TEXTS[artifact["skill_id"]]
            artifact.update(skill_id=name, instructions=instructions)
            artifact["applicability"]["summary"] = summary
            inputs = artifact["inputs"]
            inputs["required"] = ["object", *inputs["required"]]
            inputs["properties"] = {
                "object": {"type": "string", "maxLength": 1, "enum": list(IDS[:count])},
                **inputs["properties"],
            }
            for needed in artifact["dependencies"]:
                if needed["skill_id"] == "pick-box":
                    needed["skill_id"] = "pick-object"
            artifact["dependencies"] = [d for d in artifact["dependencies"]
                                        if d["skill_id"] != without]
        elif artifact["skill_id"] == "place-box":
            artifact["instructions"] = artifact["instructions"].replace("held box", "held object")
            artifact["applicability"]["summary"] = artifact["applicability"][
                "summary"].replace("Box held", "Object held")
        else:
            continue
        skills.append(entry)
    document["skills"] = skills
    tools = {t: PICK_PLACE_V1_TOOL_VERSION for t in PROTOCOL_TOOLS[TASK_PROTOCOL]}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "skills.json"
        path.write_text(json.dumps(document))
        return load_snapshot(path, tools)


def parameters_for(skill_id: str, scene: MultiScene, object_id: str | None = None
                   ) -> dict[str, Any]:
    """The informed parameters: the goal object (or ``object_id``), gripped at half height."""
    if skill_id == "place-box":
        works = [a for a in ("vertical", "angled") if a not in scene.failing_approaches]
        return {"approach": works[0]}
    chosen = object_id or scene.goal_id or IDS[0]
    height = scene.things[IDS.index(chosen)].height_m
    return {"object": chosen, "grasp_height_m": round(height / 2, 6)}


class InformedMulti:
    """Knows which box is meant: pick it and place it; abstain when it is absent or when a wrong
    box is in the gripper (there is no skill to put one back)."""

    name = "informed-multi-v1"

    def __init__(self, scene: MultiScene) -> None:
        self.scene = scene
        #: Whether it knows which place approaches fail (only once one has).
        self.knows_blocked = True

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        from mushin.data.explore import as_decision

        entries = {e["skill_id"]: e for e in request["eligible"]}
        world = self.scene.world
        held, goal = bool(world.held), self.scene.goal_id
        if goal is None or (held and IDS[self.scene.active] != goal):
            return as_decision(None, {}, None)
        skill = "place-box" if held else "pick-object"
        if skill not in entries:
            skill = "pick-and-place-object"
        if skill not in entries:
            return as_decision(None, {}, None)
        parameters = parameters_for(skill, self.scene)
        if skill == "place-box" and not self.knows_blocked:
            parameters = {"approach": "vertical"}
        return as_decision(entries[skill], parameters, None)
