"""One tabletop scene: things on the table, a goal in words, and the trouble it may hold.

Goals (Alok, 1 Jan 2027: "we need a lot of other kinds of examples"):

- ``put``: "Put the red cube on the green mat." (pick, place on a mat)
- ``stack``: "Stack the small blue cube on the yellow cylinder." (pick, place on another thing)
- ``slide``: "Slide the red cube onto the white mat." (push along the table)
- ``press``: "Press the blue button." (one of up to three buttons)

The meant thing is described by colour, by shape, or by size ("the smaller ..."). Families,
as for drawers: ``one``, ``several``, ``twins`` (two things differ only in size), ``no-match``,
``ambiguous``, ``hand`` (a person's hand is in the way at first), ``slip`` (the first grip
fails), ``heavy`` (too heavy to carry: report too_heavy), ``already`` (already done),
``moved`` (the meant thing is moved after the first look), ``far`` (out of reach),
``new-looks`` (colours and a shape never trained on) and ``combined`` (two troubles at once).

The world is uzumaki's tabletop world (``uzumaki_skills.world``) with the things added
through the rig's ``customize`` hook, as ``mushin.multi`` does: the world's "box" is pointed
at the thing a step handles (``aim``). The camera looks at the things from the robot's side.
"""

from __future__ import annotations

import colorsys
import dataclasses
import math
import random
from dataclasses import dataclass
from functools import cache
from typing import Any

GOALS = ("put", "stack", "slide", "press")
FAMILIES = ("one", "several", "twins", "no-match", "ambiguous", "hand", "slip", "heavy",
            "already", "moved", "far", "too-wide", "borderline", "new-looks", "combined")
#: The widest thing each hand holds and lets go of cleanly (measured in this simulator: a
#: Panda picks 9 cm but a cube that wide sticks between its open fingers; a G1 holds 7 cm,
#: Spot 5 cm; 1 cm more fails). Mushin is told its own hand's opening.
GRIP_MAX_M = {"panda": 0.085, "g1": 0.07, "spot": 0.05}
#: Troubles ``combined`` draws two of.
TROUBLES = ("hand", "slip", "moved", "twins", "several")
#: Families that make no sense for a goal (a button is not picked, slid or moved).
SKIP = {"press": ("heavy", "slip", "already", "moved", "too-wide", "borderline"),
        "slide": ("heavy", "slip", "too-wide", "borderline")}


#: Tasks a robot cannot do in the simulator (uzumaki has no button press for G1).
ROBOT_GOALS = {"g1": ("put", "stack", "slide")}


def goals(robot: str) -> tuple[str, ...]:
    return ROBOT_GOALS.get(robot, GOALS)


def families(goal: str) -> tuple[str, ...]:
    return tuple(f for f in FAMILIES if f not in SKIP.get(goal, ()))
TRAIN_COLOURS = ("red", "blue", "yellow", "green", "white", "black")
NEW_COLOURS = ("purple", "orange")
TRAIN_SHAPES = ("cube", "cylinder", "tall block")
NEW_SHAPES = ("mug",)
#: Hue, saturation and value ranges per colour word (many shades of each).
HSV = {
    "red": ((-0.02, 0.015), (0.75, 1.0), (0.6, 0.95)),
    "orange": ((0.065, 0.09), (0.85, 1.0), (0.85, 1.0)),
    "yellow": ((0.14, 0.17), (0.7, 1.0), (0.8, 1.0)),
    "green": ((0.29, 0.4), (0.55, 1.0), (0.4, 0.8)),
    "blue": ((0.58, 0.65), (0.65, 1.0), (0.5, 0.95)),
    "white": ((0.0, 1.0), (0.0, 0.06), (0.88, 1.0)),
    "black": ((0.0, 1.0), (0.0, 0.3), (0.05, 0.14)),
    "purple": ((0.75, 0.81), (0.55, 0.95), (0.45, 0.85)),
}
MAT_RADIUS_M = 0.045
#: Mats come in many sizes (radius), so the width Mushin reads is not a fixed 9 cm.
MAT_RADII_M = (0.03, 0.075)
BUTTON_GAP_M = 0.1
ROBOTS = ("panda", "g1", "spot")
#: Seconds the hand stays (as uzumaki_skills' hand trouble), in ms.
HAND_MS = (2500, 4500)


@dataclass(frozen=True)
class Item:
    """A thing on the table. ``kind``: object (can be picked), mat (flat, a place to put
    things), button. ``width_m`` across, ``height_m`` tall (objects)."""

    kind: str
    colour: str
    rgb: tuple[float, float, float]
    shape: str
    width_m: float
    height_m: float
    xy: tuple[float, float]
    yaw: float = 0.0
    heavy: bool = False

    def words(self, with_shape: bool = True) -> str:
        noun = {"mat": "mat", "button": "button"}.get(self.kind, self.shape)
        return f"{self.colour} {noun}" if with_shape or self.kind != "object" else self.colour


@dataclass
class TableScene:
    scene_id: str
    seed: str
    robot: str
    goal: str
    family: str
    items: list[Item]
    #: The meant thing (index into items; ``None``: nothing fits the words).
    target: int | None
    #: Where it goes (a mat, another object, or ``None`` for press).
    dest: int | None
    request: str
    expected: str  # done, no_match, ambiguous, unreachable, too_heavy
    troubles: tuple[str, ...] = ()
    hand_ms: int | None = None
    slip: bool = False
    #: Moved trouble: where the meant thing goes, and before which decision.
    moved_to: tuple[float, float] | None = None
    moved_at: int = 2
    split: str = "train"

    @property
    def objects(self) -> list[int]:
        return [i for i, it in enumerate(self.items) if it.kind == "object"]

    def describe(self) -> dict[str, Any]:
        return {"scene_id": self.scene_id, "robot": self.robot, "goal": self.goal,
                "family": self.family, "troubles": list(self.troubles), "split": self.split,
                "items": [dataclasses.asdict(i) for i in self.items], "target": self.target,
                "dest": self.dest, "expected": self.expected}


def shade(colour: str, rng: random.Random) -> tuple[float, float, float]:
    h, s, v = HSV[colour]
    hue = rng.uniform(*h) % 1.0
    return tuple(round(c, 4) for c in colorsys.hsv_to_rgb(hue, rng.uniform(*s), rng.uniform(*v)))


@cache
def _rig(name: str) -> Any:
    from uzumaki.sim import arm
    return arm.rig_named(name)


def _reach_ok(robot: str, xy: tuple[float, float]) -> bool:
    """Inside the table and the ring this robot reaches (as uzumaki's case pool)."""
    return xy in _pool(robot) or any(math.dist(xy, p) < 0.02 for p in _pool(robot))


@cache
def _pool(robot: str) -> tuple[tuple[float, float], ...]:
    from uzumaki_skills.cases import _pool as pool

    return tuple(pool(_rig(robot)))


def _place(rng: random.Random, robot: str, taken: list[tuple[float, float, float]],
           radius: float, region: tuple[tuple[float, float], ...] | None = None
           ) -> tuple[float, float] | None:
    """A free point from the robot's reach pool, ``radius`` from everything placed so far."""
    pool = list(region or _pool(robot))
    rng.shuffle(pool)
    for xy in pool:
        if all(math.dist(xy, (x, y)) >= radius + r for x, y, r in taken):
            return xy
    return None


@cache
def _kin(robot: str) -> Any:
    """The arm's kinematics in an empty tabletop world (for reach checks while drawing)."""
    from pathlib import Path

    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.cases import generate_case
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    rig = _rig(robot)
    case = generate_case(rig, "reach-check", "place")
    model = build_model(case, Path(rig.assets.verify(None)), rig, extras=extras_for(rig.base_xy))
    world = tabletop_world_class(world_base(rig))(case, FixtureClock(), model, None, rig)
    return world.kin


def reachable(robot: str, xy: tuple[float, float], height: float = 0.04) -> bool:
    from uzumaki.sim import arm

    kin = _kin(robot)
    return any(arm.plan_grasp(kin, xy[0], xy[1], yaw, height / 2, None) is not None
               for yaw in (0.0, 45.0, 90.0))


def _far_point(rng: random.Random, robot: str, taken: list[tuple[float, float, float]]
               ) -> tuple[float, float] | None:
    """A point on the table that the arm cannot reach (checked with its kinematics)."""
    rig = _rig(robot)
    bx, by = rig.base_xy
    for _ in range(300):
        x, y = rng.uniform(-0.23, 0.23), rng.uniform(-0.23, 0.23)
        if math.dist((x, y), (bx, by)) < max(math.dist(p, (bx, by)) for p in _pool(robot)):
            continue
        if not all(math.dist((x, y), (a, b)) >= 0.07 + r for a, b, r in taken):
            continue
        if not reachable(robot, (x, y)) and not reachable(robot, (x, y), 0.08):
            return round(x, 4), round(y, 4)
    return None


def _segment_gap(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
                 ) -> float:
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / max(dx * dx + dy * dy, 1e-9)))
    return math.dist(p, (ax + t * dx, ay + t * dy))


WORDINGS = {
    "put": ("Put the {obj} on the {dest}.", "Place the {obj} on the {dest}.",
            "Move the {obj} onto the {dest}.", "The {obj} belongs on the {dest}; put it there."),
    "stack": ("Stack the {obj} on the {dest}.", "Put the {obj} on top of the {dest}.",
              "Set the {obj} on the {dest}."),
    "slide": ("Slide the {obj} onto the {dest}.", "Push the {obj} over to the {dest}.",
              "Slide the {obj} until it sits on the {dest}."),
    "press": ("Press the {obj}.", "Push the {obj}.", "Press down on the {obj}."),
}
TEST_WORDINGS = {
    "put": "I need the {obj} on the {dest}, please.",
    "stack": "Could you stack the {obj} onto the {dest}?",
    "slide": "Nudge the {obj} along the table onto the {dest}.",
    "press": "Give the {obj} a press.",
}


def _object(rng: random.Random, colours: tuple[str, ...], shapes: tuple[str, ...],
            colour: str | None = None, shape: str | None = None, width: float | None = None
            ) -> Item:
    colour = colour or rng.choice(colours)
    shape = shape or rng.choice(shapes)
    w = width or round(rng.uniform(0.032, 0.048), 4)
    h = {"cube": w, "cylinder": round(rng.uniform(1.0, 1.5) * w, 4),
         "tall block": round(rng.uniform(1.5, 1.9) * w, 4), "mug": round(1.2 * w, 4)}[shape]
    return Item("object", colour, shade(colour, rng), shape, w, h, (0.0, 0.0),
                round(rng.uniform(-30, 30), 1))


def _describe(rng: random.Random, items: list[Item], target: Item, others: list[Item],
              size_word: bool) -> str:
    """Words for ``target`` among ``others`` of its kind: colour, shape, both, or size."""
    noun = {"mat": "mat", "button": "button"}.get(target.kind, target.shape)
    if size_word:
        same = [o for o in others if o.colour == target.colour and o.shape == target.shape]
        bigger = all(target.width_m > o.width_m for o in same)
        return f"{'larger' if bigger else 'smaller'} {target.colour} {noun}"
    if target.kind != "object":
        return f"{target.colour} {noun}"
    choice = rng.random()
    if choice < 0.5:
        return f"{target.colour} {noun}"
    if choice < 0.75 and not any(o.shape == target.shape for o in others):
        return noun
    return f"{target.colour} {noun}"


def fits(words: str, item: Item) -> bool:
    """Whether ``item`` fits the words (without size words)."""
    words = words.replace("larger ", "").replace("smaller ", "")
    noun = {"mat": "mat", "button": "button"}.get(item.kind, item.shape)
    colour = next((c for c in HSV if words.startswith(c + " ")), None)
    shape = words[len(colour) + 1:] if colour else words
    return (colour is None or colour == item.colour) and shape == noun


def sample(seed: str, robot: str, goal: str, family: str, split: str = "train",
           attempt: int = 0) -> TableScene | None:
    """A scene, or ``None`` when the draw does not fit this robot's reach."""
    rng = random.Random(f"{seed}:{attempt}")
    new = family == "new-looks"
    colours = NEW_COLOURS + TRAIN_COLOURS if new else TRAIN_COLOURS
    shapes = NEW_SHAPES + TRAIN_SHAPES[:2] if new else TRAIN_SHAPES
    troubles: tuple[str, ...] = ()
    if family in SKIP.get(goal, ()):
        return None
    if family == "combined":
        troubles = tuple(rng.sample([t for t in TROUBLES if t not in SKIP.get(goal, ())], 2))
    elif family in ("hand", "slip", "moved", "twins", "several", "heavy", "already", "far",
                    "too-wide", "borderline"):
        troubles = (family,)
    count = 2 + (rng.random() < 0.4)
    if "several" in troubles or family == "new-looks":
        count = rng.choice((3, 4))
    if goal == "press":
        count = 1 + (rng.random() < 0.5)
    taken: list[tuple[float, float, float]] = []
    items: list[Item] = []

    # The meant thing first.
    if goal == "press":
        tcolour = rng.choice(colours[:2] if new else colours[:4])
        target_item = Item("button", tcolour, shade(tcolour, rng), "button", 0.05, 0.03, (0, 0))
    else:
        target_item = _object(rng, colours, shapes, shape=rng.choice(shapes[:1] if new else
                                                                      shapes))
        if new:
            target_item = dataclasses.replace(target_item, colour=rng.choice(NEW_COLOURS))
            target_item = dataclasses.replace(target_item, rgb=shade(target_item.colour, rng))
    if family in ("too-wide", "borderline"):
        limit = GRIP_MAX_M[robot]
        width = limit * (rng.uniform(1.2, 1.5) if family == "too-wide" else rng.uniform(0.82, 0.92))
        width = round(min(width, 0.12), 4)
        target_item = dataclasses.replace(target_item, shape="cube", width_m=width,
                                          height_m=round(min(width, 0.05), 4))
    twins = "twins" in troubles
    group: list[Item] = [target_item]
    if twins:
        other_w = target_item.width_m * rng.choice((0.72, 1.32))
        other_w = round(min(max(other_w, 0.028), 0.055), 4)
        if abs(other_w - target_item.width_m) < 0.008:
            other_w = round(target_item.width_m + 0.012, 4)
        twin = dataclasses.replace(target_item, width_m=other_w,
                                   height_m=round(target_item.height_m * other_w
                                                  / target_item.width_m, 4),
                                   rgb=shade(target_item.colour, rng))
        if target_item.kind == "button":
            twin = dataclasses.replace(twin, width_m=0.05)
        group.append(twin)
    if family == "ambiguous":
        group.append(dataclasses.replace(target_item, rgb=shade(target_item.colour, rng),
                                         yaw=round(rng.uniform(-30, 30), 1)))
    # Others: differ from the target in colour (and maybe shape).
    pool_colours = [c for c in colours if c != target_item.colour]
    if goal == "press":
        buttons = 1 + rng.choice((1, 2))
        for _k in range(buttons - (len(group) - 1)):
            c = rng.choice(pool_colours)
            group.append(Item("button", c, shade(c, rng), "button", 0.05, 0.03, (0, 0)))
        others = [_object(rng, colours, shapes, colour=rng.choice(pool_colours))
                  for _ in range(max(1, count - 1))]
    else:
        others = [_object(rng, colours, shapes, colour=rng.choice(pool_colours))
                  for _ in range(count - len(group))]
    # Destination.
    dest_item: Item | None = None
    if goal in ("put", "slide"):
        mats = 1 + (rng.random() < 0.6)
        mat_colours = rng.sample([c for c in TRAIN_COLOURS if c != target_item.colour], mats)
        mat_items = [Item("mat", c, shade(c, rng), "mat",
                          round(2 * rng.uniform(*MAT_RADII_M), 4), 0.0015, (0, 0))
                     for c in mat_colours]
        dest_item = mat_items[0]
        others += mat_items[1:]
    elif goal == "stack":
        base_colour = rng.choice(pool_colours)
        dest_item = _object(rng, colours, ("cube", "cylinder"), colour=base_colour,
                            width=round(rng.uniform(0.042, 0.05), 4))
        dest_item = dataclasses.replace(dest_item, height_m=min(dest_item.height_m, 0.05))
    # Positions: meant group first, then the destination, then the rest.
    order = group + ([dest_item] if dest_item else []) + others
    while len(order) > 6 or sum(it.kind == "object" for it in order) > 4:
        drop = next(k for k in range(len(order) - 1, -1, -1)
                    if order[k].kind == "object" or len(order) > 6)
        if drop < len(group) + (1 if dest_item else 0):
            return None
        order.pop(drop)
    radius = {"spot": 0.06, "g1": 0.065}.get(robot, 0.05)
    far = "far" in troubles
    for k, it in enumerate(order):
        r = it.width_m / 2 if it.kind == "mat" else max(it.width_m / 2 + 0.02, 0.04)
        if it.kind == "button":
            r = BUTTON_GAP_M / 2
        xy = _far_point(rng, robot, taken) if (far and k == 0) else \
            _place(rng, robot, taken, max(r, radius))
        if xy is None:
            return None
        if goal == "slide" and dest_item is not None and k > len(group):
            a, b = items[0].xy, items[len(group)].xy
            if _segment_gap(xy, a, b) < 0.08:
                return None
        taken.append((xy[0], xy[1], max(r, radius)))
        items.append(dataclasses.replace(it, xy=(round(xy[0], 4), round(xy[1], 4))))
    target = 0
    dest = len(group) if dest_item else None
    if family == "heavy":
        items[0] = dataclasses.replace(items[0], heavy=True)
    # Words.
    same_kind = [it for it in items[1:] if it.kind == items[0].kind]
    obj_words = _describe(rng, items, items[0], same_kind, twins)
    if family == "ambiguous" and obj_words.split()[0] in ("larger", "smaller"):
        obj_words = f"{items[0].colour} {items[0].shape}"
    if family == "no-match":
        absent = rng.choice([c for c in (NEW_COLOURS if new else TRAIN_COLOURS)
                             if all(it.colour != c for it in items)])
        noun = "button" if goal == "press" else items[0].shape
        obj_words = f"{absent} {noun}"
        target = None
    dest_words = ""
    if dest is not None:
        dest_words = _describe(rng, items, items[dest], [it for k, it in enumerate(items)
                                                         if k != dest and
                                                         it.kind == items[dest].kind], False)
        if items[dest].kind == "object":
            dest_words = f"{items[dest].colour} {items[dest].shape}"
    test = split != "train"
    template = TEST_WORDINGS[goal] if test and rng.random() < 0.3 else rng.choice(WORDINGS[goal])
    request = template.format(obj=obj_words, dest=dest_words)
    # Words must still mean what we meant (the shape-only words may fit two things).
    meant = [k for k, it in enumerate(items) if fits(obj_words, it)
             and (dest is None or k != dest)]
    if family == "ambiguous":
        expected = "ambiguous"
        if len(meant) < 2:
            return None
    elif target is None:
        expected = "no_match"
        if meant:
            return None
    else:
        if not twins and meant != [0]:
            return None
        if twins and len(meant) != 2:
            return None
        expected = ("too_heavy" if family == "heavy" else "unreachable" if far
                    else "cannot_grip" if family == "too-wide" else "done")
    if dest is not None and [k for k, it in enumerate(items) if fits(dest_words, it)] != [dest]:
        return None
    if family == "already" and goal != "press":
        # The meant thing already sits where it should go.
        d = items[dest]
        on = (d.xy[0] + rng.uniform(-0.01, 0.01), d.xy[1] + rng.uniform(-0.01, 0.01)) \
            if d.kind == "mat" else d.xy
        items[0] = dataclasses.replace(items[0], xy=(round(on[0], 4), round(on[1], 4)))
    elif family == "already":
        return None  # a pressed button looks the same as one that isn't
    if goal in ("put", "stack") and expected in ("done", "ambiguous") and target is not None \
            and dest is not None:
        # The arm must be able to set the thing down there (uzumaki's place solves for it).
        lift = 2 * items[dest].height_m + items[target].height_m
        if not reachable(robot, items[dest].xy, lift):
            return None
    hand_ms = rng.randint(*HAND_MS) if "hand" in troubles else None
    moved_to = None
    if "moved" in troubles and target is not None:
        spot = _place(rng, robot, taken, radius)
        if spot is None:
            return None
        moved_to = (round(spot[0], 4), round(spot[1], 4))
    return TableScene(
        scene_id=f"table-{split}-{robot}-{goal}-{family}-{abs(hash(seed)) % 10**8:08d}",
        seed=seed, robot=robot, goal=goal, family=family, items=items, target=target, dest=dest,
        request=request, expected=expected, troubles=troubles, hand_ms=hand_ms,
        slip="slip" in troubles, moved_to=moved_to, moved_at=rng.choice((2, 2, 3)), split=split)


def draw(seed: str, robot: str, goal: str, family: str, split: str = "train"
         ) -> TableScene | None:
    for attempt in range(40):
        scene = sample(seed, robot, goal, family, split, attempt)
        if scene is not None:
            return scene
    return None
