"""The simulated world of a ``TableScene``, its camera, the object finder's marks, and the
steps Mushin can take there.

The finder stands in for an object detector (YOLOE in Uzumaki's plan): it marks the things it
sees (objects, mats, buttons) as ``b1``.. in reading order with their place in the picture and
their size in pixels, and it says nothing about colour or kind. Like a real detector it is late
and imperfect: marks are a little off, things a hand covers are not marked, and now and then a
thing is missed for one look (``MISS``).

Steps take marks; code turns a mark back into the thing nearest to it in the picture and moves
the arm (uzumaki's pick, place, push and press tools, which check every move).
"""

from __future__ import annotations

import dataclasses
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from mushin.table.scene import TableScene

MARKS = tuple(f"b{k}" for k in range(1, 7))
ASPECT = 320 / 240
SNAP = 0.07
#: The finder misses a visible thing on one look with this chance, and is this far off (u, v).
MISS = 0.04
JITTER = 0.006
#: A hand hides things within this distance of it.
HAND_HIDES_M = 0.07
HEAVY_KG = 1.5
SLIDE_STROKE_M = 0.14
PLACE_CLEAR_M = 0.003
CARRY_LIMIT_KG = 0.5


def body_name(scene: TableScene, index: int) -> str:
    """The first object is uzumaki's own "box" body; the others are added."""
    return "box" if index == scene.objects[0] else f"thing_{index}"


def _geom(parent: Any, name: str | None, kind: Any, size: list[float], pos: list[float],
          rgba: list[float], contact: bool = True) -> Any:
    g = parent.add_geom()
    if name:
        g.name = name
    g.type, g.size, g.pos, g.rgba = kind, size, pos, rgba
    if not contact:
        g.contype = g.conaffinity = 0
    return g


def _customize(scene: TableScene, before: Any) -> Any:
    def customize(spec: Any) -> None:
        import mujoco

        from mushin.multi.scene import Thing, _build

        kinds = mujoco.mjtGeom
        slot = 0
        for k, it in enumerate(scene.items):
            if it.kind != "object":
                continue
            thing = Thing(it.shape, it.colour, it.rgb, it.width_m, it.height_m,
                          density=HEAVY_KG / (it.width_m ** 2 * it.height_m) if it.heavy else 250.0)
            _build(spec, slot, thing, it.xy, it.yaw)
            if slot:
                body = spec.body(f"box_{'ABCDEF'[slot]}")
                body.name = body_name(scene, k)
                spec.geom(f"box_{'ABCDEF'[slot]}").name = body_name(scene, k)
            slot += 1
        for k, it in enumerate(scene.items):
            if it.kind == "mat":
                _geom(spec.worldbody, f"mat_{k}", kinds.mjGEOM_CYLINDER,
                      [it.width_m / 2, 0.0008, 0], [it.xy[0], it.xy[1], 0.0009], [*it.rgb, 1.0],
                      contact=False)
            elif it.kind == "button" and k != scene.target:
                base = spec.worldbody.add_body()
                base.name = f"fake_button_{k}"
                base.pos = [it.xy[0], it.xy[1], 0.0]
                _geom(base, None, kinds.mjGEOM_CYLINDER, [0.03, 0.01, 0], [0, 0, 0.01],
                      [0.2, 0.2, 0.22, 1.0])
                _geom(base, None, kinds.mjGEOM_CYLINDER, [0.018, 0.006, 0], [0, 0, 0.027],
                      [*it.rgb, 1.0])
        if scene.target is not None and scene.items[scene.target].kind == "button":
            spec.geom("button_cap").rgba = [*scene.items[scene.target].rgb, 1.0]
        if before is not None:
            before(spec)
        for exclude in list(spec.excludes):
            names = [exclude.bodyname1, exclude.bodyname2]
            if "box" in names:
                other = names[1 - names.index("box")]
                for k in scene.objects[1:]:
                    more = spec.add_exclude()
                    more.bodyname1, more.bodyname2 = body_name(scene, k), other

    return customize


def _world_class(base: type) -> type:
    class TableWorld(base):  # type: ignore[misc, valid-type]
        table: TableScene

        def scene_view(self) -> tuple[float, float, float, float, float, float]:
            xs = [it.xy for it in self.table.items]
            x = sum(p[0] for p in xs) / len(xs)
            y = sum(p[1] for p in xs) / len(xs)
            bx, by = self.rig.base_xy
            azimuth = math.degrees(math.atan2(y - by, x - bx))
            return (round(x, 4), round(y, 4), 0.02, 0.62, round(azimuth, 2), -48.0)

        def box_mass(self) -> float:
            return float(self.model.body_mass[self.model.geom_bodyid[self._box]])

    return TableWorld


def make_world(scene: TableScene, asset_dir: Path | None = None) -> Any:
    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim import arm
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.cases import generate_case
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    rig0 = arm.rig_named(scene.robot)
    first = scene.items[scene.objects[0]] if scene.objects else None
    press = scene.target is not None and scene.items[scene.target].kind == "button"
    case = generate_case(rig0, scene.seed, "press")
    hand_at = scene.items[scene.target if scene.target is not None else 0].xy
    case = dataclasses.replace(
        case, box_size_m=first.height_m if first else 0.04,
        initial_xy_m=first.xy if first else (0.0, 0.0),
        initial_yaw_deg=first.yaw if first else 0.0,
        button_xy_m=scene.items[scene.target].xy if press else None,
        target_xy_m=hand_at, hand_leaves_ms=scene.hand_ms,
        misgrasp_picks=1 if scene.slip else 0, heavy=False, looks_heavy=False)
    rig = dataclasses.replace(rig0, customize=_customize(scene, rig0.customize))
    root = Path(rig.assets.verify(asset_dir))
    model = build_model(case, root, rig, extras=extras_for(rig.base_xy))
    cls = _world_class(tabletop_world_class(world_base(rig)))
    cls.table = scene
    world = cls(case, FixtureClock(), model, None, rig)
    world.table = scene
    world.handlers()["observe"]({})
    if scene.goal == "stack" and scene.family == "already" and scene.target is not None \
            and scene.dest is not None:
        _stack_on(world, scene.target, scene.dest)
    if not press:
        # No real button in this scene: uzumaki's press then refuses.
        world.case = dataclasses.replace(world.case, button_xy_m=None)
    return world


def _stack_on(world: Any, index: int, dest: int) -> None:
    """Start with item ``index`` already resting on item ``dest`` (a finished stack)."""
    import mujoco

    it, d = world.table.items[index], world.table.items[dest]
    joint = world.model.body(body_name(world.table, index)).jntadr[0]
    at, dof = world.model.jnt_qposadr[joint], world.model.jnt_dofadr[joint]
    world.data.qpos[at: at + 3] = [d.xy[0], d.xy[1], d.height_m + it.height_m / 2 + 0.002]
    world.data.qpos[at + 3: at + 7] = [1.0, 0.0, 0.0, 0.0]
    world.data.qvel[dof: dof + 6] = 0.0
    mujoco.mj_forward(world.model, world.data)
    for _ in range(300):  # let it settle
        mujoco.mj_step(world.model, world.data)


def aim(world: Any, index: int) -> None:
    """Point the world's "box" at item ``index`` (an object)."""
    model, name = world.model, body_name(world.table, index)
    joint = model.body(name).jntadr[0]
    world._box = model.geom(name).id
    world._box_qpos = model.jnt_qposadr[joint]
    world._box_dof = model.jnt_dofadr[joint]
    world.settled_since_ms = None
    world.released_ms = None


def pose(world: Any, index: int) -> tuple[float, float, float]:
    """Item ``index``'s centre now (x, y, z); mats and buttons do not move."""
    it = world.table.items[index]
    if it.kind != "object":
        return it.xy[0], it.xy[1], 0.0 if it.kind == "mat" else 0.03
    p = world.data.xpos[world.model.body(body_name(world.table, index)).id]
    return float(p[0]), float(p[1]), float(p[2])


def move_thing(world: Any, index: int, xy: tuple[float, float]) -> None:
    """Someone moves item ``index`` to ``xy`` (the moved trouble)."""
    import mujoco

    joint = world.model.body(body_name(world.table, index)).jntadr[0]
    at, dof = world.model.jnt_qposadr[joint], world.model.jnt_dofadr[joint]
    world.data.qpos[at: at + 3] = [xy[0], xy[1], world.table.items[index].height_m / 2 + 0.0005]
    world.data.qpos[at + 3: at + 7] = [1.0, 0.0, 0.0, 0.0]
    world.data.qvel[dof: dof + 6] = 0.0
    mujoco.mj_forward(world.model, world.data)


def hand_xy(world: Any) -> tuple[float, float] | None:
    return None if world.workspace_clear() else tuple(world.case.target_xy_m)


def _geoms_of(world: Any, index: int) -> set[int]:
    it = world.table.items[index]
    model = world.model
    if it.kind == "object":
        body = model.body(body_name(world.table, index)).id
        return {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body}
    if it.kind == "mat":
        return {model.geom(f"mat_{index}").id}
    name = "button_base" if index == world.table.target else f"fake_button_{index}"
    body = model.body(name).id
    kids = {b for b in range(model.nbody) if b == body or int(model.body_parentid[b]) == body}
    return {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in kids}


def _point_of(world: Any, index: int) -> tuple[float, float, float]:
    x, y, z = pose(world, index)
    it = world.table.items[index]
    if it.kind == "object":
        return x, y, z + it.height_m * 0.2
    return x, y, 0.002 if it.kind == "mat" else 0.032


def finder(world: Any, camera: Any, rng: random.Random, perfect: bool = False
           ) -> tuple[dict[str, tuple[float, float]], dict[str, int], dict[str, int]]:
    """The finder's marks in ``camera``'s picture now: ``{mark: (u, v)}``, ``{mark: size_px}``
    and, for the record only, ``{mark: item index}``. Things the camera cannot see (behind the
    arm, out of frame, in the hand) are not marked."""
    held = held_index(world)
    seen = []
    for k, it in enumerate(world.table.items):
        if k == held:
            continue
        point = _point_of(world, k)
        at = camera.uv(point)
        if at is None:
            continue
        u, v = at
        if not (0.02 < u < 0.98 and 0.02 < v < 0.98):
            continue
        if not camera.sees(point, _geoms_of(world, k)):
            continue
        if not perfect and rng.random() < MISS:
            continue
        x, y, z = point
        half = it.width_m / 2
        ends = [camera.uv((x + a, y + b, z)) for a, b in ((-half, 0), (half, 0), (0, -half),
                                                          (0, half))]
        if any(e is None for e in ends):
            continue
        size = 320 * max(math.hypot(ends[0][0] - ends[1][0], ends[0][1] - ends[1][1]),
                         math.hypot(ends[2][0] - ends[3][0], ends[2][1] - ends[3][1]))
        if not perfect:
            u, v = u + rng.gauss(0, JITTER), v + rng.gauss(0, JITTER)
        seen.append((round(v, 2), u, v, round(size), k))
    seen.sort()
    marks = {m: (round(u, 4), round(v, 4)) for m, (_, u, v, _, _) in zip(MARKS, seen, strict=False)}
    sizes = {m: s for m, (_, _, _, s, _) in zip(MARKS, seen, strict=False)}
    which = {m: k for m, (_, _, _, _, k) in zip(MARKS, seen, strict=False)}
    return marks, sizes, which


#: A detection's 3D position error (the finder's depth), and how close two detections from
#: different cameras must be to count as one thing.
DEPTH_ERROR_M = 0.008
MERGE_M = 0.06


def detect(world: Any, camera: Any, rng: random.Random, perfect: bool = False) -> list[tuple]:
    """One camera's detections: ``(u, v, size_px, item index, measured xyz)``; the item index
    is for the record only."""
    marks, sizes, which = finder(world, camera, rng, perfect)
    out = []
    for m, (u, v) in marks.items():
        k = which[m]
        point = np.asarray(_point_of(world, k), dtype=float)
        if not perfect:
            point = point + np.array([rng.gauss(0, DEPTH_ERROR_M) for _ in range(3)])
        out.append((u, v, sizes[m], k, point))
    return out


def merge(per_camera: dict[str, list[tuple]], order: list[str]
          ) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """All cameras' detections as marks: a thing two cameras see is one mark, matched by its
    measured 3D position. ``({mark: {"views": {camera: (u, v)}, "size_px", "xyz"}}, {mark:
    item index})``."""
    groups: list[list[tuple]] = []
    for cam in order:
        for u, v, size, k, point in per_camera.get(cam, []):
            f = (cam, u, v, size, k, point)
            near = [(float(np.linalg.norm(np.mean([h[5] for h in g], axis=0) - point)), i)
                    for i, g in enumerate(groups) if cam not in {h[0] for h in g}]
            near = [n for n in near if n[0] < MERGE_M]
            if near:
                groups[min(near)[1]].append(f)
            else:
                groups.append([f])
    groups.sort(key=lambda g: (order.index(g[0][0]), round(g[0][2], 2), g[0][1]))
    out, which = {}, {}
    for m, g in zip(MARKS, groups, strict=False):
        out[m] = {"views": {h[0]: (h[1], h[2]) for h in g},
                  "size_px": max(h[3] for h in g),
                  "xyz": tuple(round(float(c), 3) for c in np.mean([h[5] for h in g], axis=0))}
        which[m] = max({h[4] for h in g}, key=lambda k: sum(h[4] == k for h in g))
    return out, which


# --------------------------------------------------------------------------- the robot's camera
#: Cameras mounted on the robots: (link, offset in the link's frame, looking direction in the
#: link's frame, vertical field of view in degrees). Panda: a camera on a short mast on its
#: base (as DROID's); G1: its head camera; Spot: its gripper camera, with the arm lifted into a
#: look pose before each picture.
def _unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)  # type: ignore[return-value]


MOUNTS = {
    "panda": ("link0", (0.12, 0.26, 0.62), _unit((0.33, -0.26, -0.62)), 46.0),
    "g1": ("torso_link", (0.06, 0.0, 0.43), _unit((0.67, 0.0, -0.74)), 58.0),
    "spot": ("arm_link_wr1", (0.2, 0.0, 0.0), (1.0, 0.0, 0.0), 60.0),
}
#: Every camera each robot carries, by name; the first is its main camera. A mount whose link is
#: ``@site`` is given in the hand's tool frame (x along the approach, z along the jaws): a wrist
#: camera 10 cm back from the fingertips and 5 cm to the side, looking past the fingers. G1's
#: second view is a chest camera (an add-on: its arm moves aside to look, so a wrist camera
#: would see the floor); Spot's is its front body camera (stereo there; drawn in colour).
CAMERAS = {
    "panda": {"mast": MOUNTS["panda"],
              "wrist": ("@site", (-0.1, 0.05, 0.0), _unit((1.0, -0.3, 0.0)), 60.0)},
    "g1": {"head": MOUNTS["g1"],
           "chest": ("torso_link", (0.1, 0.0, 0.2), _unit((1.0, 0.0, -1.05)), 62.0)},
    "spot": {"gripper": MOUNTS["spot"],
             "front": ("body", (0.45, 0.0, 0.14), _unit((1.0, 0.0, -1.0)), 62.0)},
}
#: Robots that lift the arm to look before each picture, and the hand's height then.
LOOK_HEIGHT = {"spot": (0.5, 0.45, 0.4, 0.36)}
#: Robots that move the arm aside before each picture (its rest pose hides the table), and
#: where the hand goes then: sideways and forward of the base (metres) and its height.
ASIDE = {"g1": ((-0.3, 0.1, 0.26), (-0.3, 0.05, 0.18), (-0.25, 0.1, 0.26), (-0.3, 0.15, 0.1))}
#: How far a real mount may sit from the drawing (metres, degrees).
MOUNT_TOLERANCE = (0.015, 3.0, 3.0)


def _REAL_ONLY() -> Any:  # noqa: N802
    """Draw only what a real camera sees: no sites (the tool-centre ball) and no geoms of
    group 1 and up (uzumaki's goal marker and other helpers)."""
    import mujoco

    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    option.geomgroup[:] = 0
    option.geomgroup[0] = 1
    option.geomgroup[2] = 1  # robot meshes that some models put in group 2
    return option


class RobotCamera:
    """The picture from the camera mounted on the robot (its own body in view), and where a
    point appears in it."""

    def __init__(self, world: Any, rng: random.Random, width: int = 320, height: int = 240,
                 mount: tuple | None = None) -> None:
        import mujoco

        body, offset, forward, fovy = mount or MOUNTS[world.table.robot]
        dx, da, df = MOUNT_TOLERANCE
        offset, forward = np.array(offset, dtype=float), np.array(forward, dtype=float)
        if body == "@site":  # tool frame -> the hand link's frame
            site = world.model.site(world.rig.site)
            body = world.model.body(site.bodyid[0]).name
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, site.quat)
            R = R.reshape(3, 3)
            offset, forward = site.pos + R @ offset, R @ forward
        self.body = world.model.body(body).id
        self.offset = offset + np.array([rng.uniform(-dx, dx) for _ in range(3)])
        yaw, pitch = math.radians(rng.uniform(-da, da)), math.radians(rng.uniform(-da, da))
        f = np.array(forward)
        f = np.array([f[0] * math.cos(yaw) - f[1] * math.sin(yaw),
                      f[0] * math.sin(yaw) + f[1] * math.cos(yaw), f[2]])
        f[2] += pitch
        self.forward = f / np.linalg.norm(f)
        self.fovy = fovy + rng.uniform(-df, df)
        self.world, self.width, self.height = world, width, height
        self.renderer = mujoco.Renderer(world.model, height, width)

    def angles(self) -> tuple[Any, float, float]:
        """The eye, and MuJoCo free-camera azimuth and elevation (degrees) of this camera now.
        A camera looking nearly straight down takes its azimuth from the mount's own axes, so
        the picture keeps its roll."""
        world = self.world
        R = world.data.xmat[self.body].reshape(3, 3)
        eye = world.data.xpos[self.body] + R @ self.offset
        f = R @ self.forward
        f = f / np.linalg.norm(f)
        elevation = math.degrees(math.asin(max(-1.0, min(1.0, float(f[2])))))
        if math.hypot(f[0], f[1]) > 0.2:
            azimuth = math.degrees(math.atan2(f[1], f[0]))
        else:  # the picture's "up" is the mount axis that lies most level
            axis = max((R[:, i] for i in range(3)), key=lambda a: abs(a @ f) < 0.9 and
                       math.hypot(a[0], a[1]))
            azimuth = math.degrees(math.atan2(axis[1], axis[0]))
            elevation = max(elevation, -89.0) if elevation < 0 else min(elevation, 89.0)
        return eye, azimuth, elevation

    def frame(self) -> tuple[Any, Any, Any, Any]:
        """Eye, forward, right and up, exactly as MuJoCo's free camera draws them."""
        eye, azimuth, elevation = self.angles()
        az, el = math.radians(azimuth), math.radians(elevation)
        f = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)])
        right = np.cross(f, up)
        return eye, f, right, up

    def picture(self) -> Any:
        import mujoco

        eye, azimuth, elevation = self.angles()
        f = self.frame()[1]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = eye + f * 0.5
        cam.distance = 0.5
        cam.azimuth, cam.elevation = azimuth, elevation
        model = self.world.model
        saved = model.vis.global_.fovy
        model.vis.global_.fovy = self.fovy
        try:
            self.renderer.update_scene(self.world.data, cam, scene_option=_REAL_ONLY())
            return self.renderer.render().copy()
        finally:
            model.vis.global_.fovy = saved

    def uv(self, point: Any) -> tuple[float, float] | None:
        eye, f, right, up = self.frame()
        rel = np.asarray(point, dtype=float) - eye
        depth = float(rel @ f)
        if depth <= 0.02:
            return None
        focal = 0.5 / math.tan(math.radians(self.fovy) / 2)
        u = 0.5 + float(rel @ right) / depth * focal / (self.width / self.height)
        v = 0.5 - float(rel @ up) / depth * focal
        return u, v

    def sees(self, point: Any, own: set[int]) -> bool:
        """Whether nothing but the thing itself (geoms ``own``) is between the camera and
        ``point``."""
        import mujoco

        eye, _, _, _ = self.frame()
        target = np.asarray(point, dtype=float)
        direction = target - eye
        length = float(np.linalg.norm(direction))
        geom = np.array([-1], dtype=np.int32)
        hit = mujoco.mj_ray(self.world.model, self.world.data, eye, direction / length, None, 1,
                            self.body, geom)
        return hit < 0 or hit >= length - 0.006 or int(geom[0]) in own

    def close(self) -> None:
        self.renderer.close()


#: Joint look poses, per robot, for arms whose camera view needs the arm out of the way.
LOOK_JOINTS: dict[str, tuple[float, ...]] = {}


#: Robots whose arm goes back to its ready pose to look (out of the fixed camera's view).
READY_TO_LOOK = ("panda",)


def look(world: Any) -> None:
    """Move to the look pose: the camera's view, with the arm out of the way (robots whose
    camera is on the hand or whose arm hides the table). G1 keeps a held thing where it is
    (swinging its arm aside shakes it out of the hand)."""
    if world.held and world.table.robot in ASIDE:
        ready = np.asarray(world.rig.ready, dtype=float)
        if max(abs(world.data.ctrl[world.arms[0].joints] - ready)) > 1e-3:
            world._move(ready, 1.2)  # slowly back to ready: the thing stays in the hand
        return
    pose = LOOK_JOINTS.get(world.table.robot)
    if pose is not None:
        now = world.data.ctrl[world.arms[0].joints].copy()
        if abs(now[0] - pose[0]) > 1e-3 or max(abs(now[1:] - np.asarray(pose[1:]))) > 1e-3:
            up = now.copy()
            up[0] = max(now[0], pose[0])
            world._move(up, 0.4)
            world._move(np.asarray(pose), 0.8)
        return
    bx, by = world.rig.base_xy
    for side, ahead, h in ASIDE.get(world.table.robot, ()):
        q = world.kin.solve((bx + side, by + ahead, h), math.pi / 2)
        if q is not None:
            world._move(q, 0.8)
            return
    heights = LOOK_HEIGHT.get(world.table.robot)
    if heights is None:
        if world.table.robot in READY_TO_LOOK:
            ready = np.asarray(world.rig.ready, dtype=float)
            if max(abs(world.data.ctrl[world.arms[0].joints] - ready)) > 1e-3:
                world._move(ready, 0.8)  # a held thing stays in the hand, the arm out of view
        return
    xs = [it.xy for it in world.table.items]
    cx, cy = sum(p[0] for p in xs) / len(xs), sum(p[1] for p in xs) / len(xs)
    yaw = math.atan2(cy - by, cx - bx)
    hx, hy = cx - 0.1 * math.cos(yaw), cy - 0.1 * math.sin(yaw)
    for h in heights:
        q = world.kin.solve((hx, hy, h), yaw)
        if q is not None:
            world._move(q, 1.0)
            return


def unlook(world: Any) -> None:
    """Back from the look pose to the ready pose before a move (robots that have one), so
    every move starts from where uzumaki's planner expects the arm."""
    robot = world.table.robot
    if world.held and robot in ASIDE:
        return
    if robot in ASIDE or robot in LOOK_HEIGHT or robot in LOOK_JOINTS:
        world._move(np.asarray(world.rig.ready, dtype=float), 0.8)


def item_at(world: Any, point: tuple[float, float]) -> int | None:
    """The item whose centre is nearest ``point`` in the robot camera's picture, within the
    snap (``world.camera`` is the camera the marks came from)."""
    best = None
    held = held_index(world)
    for k in range(len(world.table.items)):
        if k == held:
            continue
        at = world.camera.uv(_point_of(world, k))
        if at is None:
            continue
        u, v = at
        d = math.hypot((u - point[0]) * ASPECT, v - point[1])
        if d <= SNAP and (best is None or d < best[0]):
            best = (d, k)
    return None if best is None else best[1]


def _call(world: Any, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    tools = world.handlers()
    observation = tools["observe"]({})
    return tools[tool]({"observation_id": observation["observation_id"], **args})


def held_index(world: Any) -> int | None:
    if not world.held:
        return None
    for k in world.table.objects:
        if world.model.geom(body_name(world.table, k)).id == world._box:
            return k
    return None


def felt(world: Any, rng: random.Random) -> dict[str, float]:
    """What the robot's own motors report after a step, with sensor noise: how far the fingers
    are open, and the load the arm feels (kg). Never the simulator's contacts."""
    arm = world.arms[0]
    gap = float(world.data.qpos[arm.gripper_qpos])
    k = held_index(world)
    load = world.table.items[k].height_m and float(world.model.body_mass[
        world.model.body(body_name(world.table, k)).id]) if k is not None else 0.0
    return {"fingers": round(gap + rng.gauss(0, 0.0005), 4),
            "load_kg": round(max(0.0, load + rng.gauss(0, 0.05)), 2)}


def run_step(world: Any, step: str, args: dict[str, Any],
             rng: random.Random | None = None) -> dict[str, Any]:
    """Run one step (``felt`` readings are added by ``run_step_felt``).

    ``args`` holds points (``point_u``, ``point_v``; for slide also ``to_u``,
    ``to_v``) already turned from marks by the caller. Returns the history entry."""
    entry: dict[str, Any] = {"step": step, "args": {k: v for k, v in args.items()
                                                     if not k.startswith(("point", "to_"))},
                             "done": False, "reason": None}

    def fail(reason: str) -> dict[str, Any]:
        entry["reason"] = reason
        return entry

    def target(prefix: str = "point") -> int | None:
        if f"{prefix}_u" not in args:
            return None
        cameras = getattr(world, "cameras", None) or {}
        main = world.camera
        world.camera = cameras.get(args.get(f"{prefix}_camera"), main)
        try:
            return item_at(world, (args[f"{prefix}_u"], args[f"{prefix}_v"]))
        finally:
            world.camera = main

    # which things the points mean, from the cameras as they were when the picture was taken
    resolved = {prefix: target(prefix) for prefix in ("point", "to")}
    def target(prefix: str = "point") -> int | None:  # noqa: F811 - the resolved targets
        return resolved[prefix]
    if step in ("pick", "place", "slide", "press", "let-go"):
        unlook(world)
    if step == "wait":
        reply = _call(world, "wait", {"seconds": float(args.get("seconds", 2.0))})
        entry["done"] = reply.get("status") == "ok"
        entry["clear"] = world.workspace_clear()
        return entry
    if step == "let-go":
        k = held_index(world)
        if k is None:
            return fail("not_held")
        x, y, _ = pose(world, k)
        h = world.table.items[k].height_m
        reply = _call(world, "place", {"x_m": x, "y_m": y, "z_m": h / 2 + PLACE_CLEAR_M,
                                       "yaw_deg": 0.0})
        entry["done"] = reply.get("status") == "ok"
        entry["reason"] = None if entry["done"] else reply.get("reason", "rejected")
        return entry
    k = target()
    if k is None:
        return fail("nothing_there")
    it = world.table.items[k]
    x, y, z = pose(world, k)
    if step == "pick":
        if it.kind != "object":
            return fail("cannot_pick")
        if world.held:
            return fail("already_held")
        aim(world, k)
        _, _, yaw = _yaw(world, k)
        reply = _call(world, "pick", {"x_m": x, "y_m": y, "yaw_deg": yaw,
                                      "grasp_height_m": round(it.height_m / 2, 4)})
        entry["done"] = reply.get("status") == "ok"
        if not entry["done"]:
            entry["reason"] = reply.get("detail") or reply.get("reason", "rejected")
            if entry["reason"] == "misgrasp" and world.box_mass() > CARRY_LIMIT_KG:
                # The motors strained and the load did not come up: felt as too heavy.
                entry["reason"] = "too_heavy"
        return entry
    if step == "place":
        held = held_index(world)
        if held is None:
            return fail("not_held")
        h = world.table.items[held].height_m
        if it.kind == "object":
            top = z + it.height_m / 2
            if math.dist((x, y), pose(world, held)[:2]) < 0.005:
                return fail("cannot_place")
        elif it.kind == "mat":
            top = 0.0
        else:
            return fail("cannot_place")
        reply = _call(world, "place", {"x_m": x, "y_m": y,
                                       "z_m": round(top + h / 2 + PLACE_CLEAR_M, 4),
                                       "yaw_deg": 0.0})
        entry["done"] = reply.get("status") == "ok"
        entry["reason"] = None if entry["done"] else reply.get("reason", "rejected")
        return entry
    if step == "slide":
        if it.kind != "object":
            return fail("cannot_slide")
        if world.held:
            return fail("already_held")
        to = target("to")
        if to is None:
            return fail("nothing_there")
        tx, ty, _ = pose(world, to)
        delta = np.array([tx - x, ty - y])
        length = float(np.linalg.norm(delta))
        if length < 0.004:
            entry["done"] = True
            entry["moved_m"] = 0.0
            return entry
        stroke = min(length, SLIDE_STROKE_M)
        goal = np.array([x, y]) + delta / length * stroke
        aim(world, k)
        reply = _call(world, "push", {"x_m": x, "y_m": y, "to_x_m": float(goal[0]),
                                      "to_y_m": float(goal[1]),
                                      "size_m": float(min(max(it.width_m, 0.01), 0.1))})
        nx, ny, _ = pose(world, k)
        entry["moved_m"] = round(math.dist((x, y), (nx, ny)), 4)
        entry["done"] = reply.get("status") == "ok" and entry["moved_m"] > 0.005
        if not entry["done"]:
            entry["reason"] = reply.get("reason") or "push_missed"
        return entry
    if step == "press":
        if it.kind != "button":
            return fail("cannot_press")
        if k != world.table.target:
            # A look-alike: the arm presses it (it only moves the world's clock and the arm).
            world.wrong_press = True
            reply = _call(world, "wait", {"seconds": 1.5})
            entry["done"] = True
            return entry
        reply = _call(world, "press", {"x_m": x, "y_m": y})
        entry["done"] = reply.get("status") == "ok" and bool(reply.get("pressed"))
        world.pressed = world.pressed or entry["done"]
        if not entry["done"]:
            entry["reason"] = reply.get("reason") or "no_click"
        return entry
    return fail("unknown_step")


def _yaw(world: Any, index: int) -> tuple[float, float, float]:
    from uzumaki.sim.world import _yaw_deg

    model = world.model
    at = model.jnt_qposadr[model.body(body_name(world.table, index)).jntadr[0]]
    q = world.data.qpos[at: at + 7]
    return float(q[0]), float(q[1]), _yaw_deg(q[3:7])


def run_step_felt(world: Any, step: str, args: dict[str, Any], rng: random.Random
                  ) -> dict[str, Any]:
    entry = run_step(world, step, args)
    if step in ("pick", "place", "let-go", "slide", "press"):
        entry["felt"] = felt(world, rng)
    return entry


def placed_on(world: Any, index: int, dest: int) -> bool:
    """Whether item ``index`` rests on item ``dest`` (a mat or another object)."""
    x, y, z = pose(world, index)
    it, d = world.table.items[index], world.table.items[dest]
    dx, dy, dz = pose(world, dest)
    if d.kind == "mat":
        return math.dist((x, y), (dx, dy)) <= d.width_m / 2 and abs(z - it.height_m / 2) < 0.01
    on_top = dz + d.height_m / 2 + it.height_m / 2
    return math.dist((x, y), (dx, dy)) <= max(d.width_m / 2, 0.02) and abs(z - on_top) < 0.012
