"""Hard scenes and rollout perturbations for uzumaki's MuJoCo arm worlds.

Mushin's v0.1 data only injects the fixture faults (a few misgrasps, stale observations, an
unreachable target now and then), so in most scenes every sensible choice works and the rule
selector is already right. This module adds the situations where the choice matters, without
changing the pinned uzumaki checkout: it wraps ``SimWorld.observe``, ``pick`` and ``place`` (the
arm bodies' worlds all call through to them) and reads the scene's ``Scenario`` from a
process-local slot that ``scenario()`` sets around each run.

Scene faults (fixed for the whole episode):

- ``reported_size_m``: the size the perception stack reports differs from the true box size (a
  lookalike box, or a wrong catalogue entry). ``target_pose.z_m`` follows the reported size, so the
  rule selector's grasp height is wrong; only the camera frames show the real box.
- ``failing_approaches``: place approaches that fail every time, leaving the box held and the
  scene unchanged (uzumaki later added the same fault upstream as ``failing_place_approaches``).
  The other approach takes the normal vertical motion.
- ``misgrasp_picks`` / ``unreachable`` from the case itself (a stuck box is ``misgrasp_picks``
  of 1000).

Rollout perturbations (``Perturbation``) start at one decision and stay for the rest of the
rollout: box friction, a small bump of the box when it is not held, an extra pose-estimate error,
and a chance that each later pick misses. They turn a deterministic counterfactual into a
success *rate*.
"""

from __future__ import annotations

import dataclasses
import math
import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

#: Box friction in uzumaki.sim.scene (sliding, torsional, rolling).
BASE_FRICTION = (1.0, 0.005, 0.0001)


@dataclass(frozen=True)
class Perturbation:
    friction_scale: float = 1.0
    bump_xy_m: tuple[float, float] = (0.0, 0.0)
    bump_yaw_deg: float = 0.0
    estimate_xy_m: tuple[float, float] = (0.0, 0.0)
    estimate_yaw_deg: float = 0.0
    miss_rate: float = 0.0
    seed: int = 0

    @staticmethod
    def sample(rng: random.Random) -> Perturbation:
        """The label-time noise model: what a real cell varies between two tries of one
        choice (materials, a slightly moved object, perception error, an unreliable grip)."""
        bearing = rng.uniform(0, 2 * math.pi)
        bump = rng.uniform(0.0, 0.006)
        error = abs(rng.gauss(0.0, 0.004))
        bearing2 = rng.uniform(0, 2 * math.pi)
        return Perturbation(
            friction_scale=round(rng.uniform(0.5, 1.3), 3),
            bump_xy_m=(round(bump * math.cos(bearing), 5), round(bump * math.sin(bearing), 5)),
            bump_yaw_deg=round(rng.uniform(-6.0, 6.0), 2),
            estimate_xy_m=(round(error * math.cos(bearing2), 5),
                           round(error * math.sin(bearing2), 5)),
            estimate_yaw_deg=round(rng.gauss(0.0, 2.0), 2),
            miss_rate=0.08,
            seed=rng.getrandbits(32),
        )

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Scenario:
    """A scene's faults, and the perturbation (if any) armed for the current rollout."""

    reported_size_m: float | None = None
    failing_approaches: tuple[str, ...] = ()
    perturbation: Perturbation | None = None
    #: Set by ``arm()``: the perturbation starts at the next decision after this many.
    start_after: int | None = None
    # Runtime state of one rollout.
    world: Any = None
    active: bool = False
    rng: random.Random = field(default_factory=random.Random)

    def spec(self) -> dict[str, Any]:
        return {"reported_size_m": self.reported_size_m,
                "failing_approaches": list(self.failing_approaches)}


_CURRENT: Scenario | None = None
_INSTALLED = False


@contextmanager
def scenario(current: Scenario | None) -> Iterator[Scenario | None]:
    """Run the enclosed simulation with ``current``'s faults (``None``: plain uzumaki)."""
    global _CURRENT
    install()
    previous, _CURRENT = _CURRENT, current
    if current is not None:
        current.world, current.active = None, False
        if current.perturbation is not None:
            current.rng = random.Random(current.perturbation.seed)
    try:
        yield current
    finally:
        _CURRENT = previous


def activate() -> None:
    """Start the armed perturbation now (called by the replay at the forced decision)."""
    s = _CURRENT
    if s is None or s.perturbation is None or s.active or s.world is None:
        return
    s.active = True
    world, p = s.world, s.perturbation
    import mujoco

    box = world.model.geom("box").id
    world.model.geom_friction[box] = [BASE_FRICTION[0] * p.friction_scale, *BASE_FRICTION[1:]]
    if not world.held and (p.bump_xy_m != (0.0, 0.0) or p.bump_yaw_deg):
        adr = world._box_qpos
        world.data.qpos[adr] += p.bump_xy_m[0]
        world.data.qpos[adr + 1] += p.bump_xy_m[1]
        w, x, y, z = (float(v) for v in world.data.qpos[adr + 3: adr + 7])
        half = math.radians(p.bump_yaw_deg) / 2
        c, s_ = math.cos(half), math.sin(half)
        # Rotate about the world z axis: q' = (c, 0, 0, s) * q.
        world.data.qpos[adr + 3: adr + 7] = [c * w - s_ * z, c * x - s_ * y,
                                             c * y + s_ * x, c * z + s_ * w]
        mujoco.mj_forward(world.model, world.data)


def install() -> None:
    """Wrap the arm world's tools once per process (a no-op without a current scenario)."""
    global _INSTALLED
    if _INSTALLED:
        return
    from uzumaki.fixture_env import TOOL_MS
    from uzumaki.sim.world import SimWorld

    from mushin.hard import speed

    speed.install()

    init, observe, pick, place = SimWorld.__init__, SimWorld.observe, SimWorld.pick, SimWorld.place

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        if _CURRENT is not None and _CURRENT.world is None:
            _CURRENT.world = self

    def wrapped_observe(self: Any, args: dict[str, Any]) -> dict[str, Any]:
        reply = observe(self, args)
        s = _CURRENT
        if s is None or s.world is not self or reply.get("status") != "ok":
            return reply
        if s.reported_size_m is not None and isinstance(reply.get("target_pose"), dict):
            reply["target_pose"]["z_m"] = round(s.reported_size_m / 2, 6)
        if s.active and s.perturbation is not None:
            p, estimate = s.perturbation, reply.get("object_pose_estimate")
            if isinstance(estimate, dict):
                estimate["x_m"] = round(estimate["x_m"] + p.estimate_xy_m[0], 6)
                estimate["y_m"] = round(estimate["y_m"] + p.estimate_xy_m[1], 6)
                estimate["yaw_deg"] = round(estimate["yaw_deg"] + p.estimate_yaw_deg, 6)
        return reply

    def wrapped_pick(self: Any, args: dict[str, Any]) -> dict[str, Any]:
        s = _CURRENT
        if (s is None or s.world is not self or not s.active or s.perturbation is None
                or s.rng.random() >= s.perturbation.miss_rate):
            return pick(self, args)
        case = self.case
        # One extra physical miss: the fixture fault closes the gripper at hover height.
        self.case = dataclasses.replace(case, misgrasp_picks=max(case.misgrasp_picks,
                                                                 self.picks + 1))
        try:
            return pick(self, args)
        finally:
            self.case = case

    def wrapped_place(self: Any, args: dict[str, Any]) -> dict[str, Any]:
        s = _CURRENT
        approach = args.get("approach", "vertical")
        if s is None or s.world is not self or approach not in s.failing_approaches:
            return place(self, args)
        reason, context = self._admission(args, ("x_m", "y_m", "z_m", "yaw_deg"))
        if reason is not None or not self.held:
            return place(self, args)  # the normal rejection path
        self._log("place", None, context)
        self._idle(TOOL_MS["place"])
        self._last_result = "place_failed"
        return self._reply("error", released=False, reason="placement_failure")

    SimWorld.__init__ = wrapped_init  # type: ignore[method-assign]
    SimWorld.observe = wrapped_observe  # type: ignore[method-assign]
    SimWorld.pick = wrapped_pick  # type: ignore[method-assign]
    SimWorld.place = wrapped_place  # type: ignore[method-assign]
    _INSTALLED = True


def single_thread_blas() -> None:
    """One BLAS thread per process (workers inherit it): the matrices are at most 7x7, and
    threads only make parallel workers fight over the cores. Call before starting a pool."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")


def oracle_parameters(skill_id: str, observation: dict[str, Any], case: Any,
                      current: Scenario | None) -> dict[str, Any]:
    """The parameters a perfectly informed selector would pass: the true half box size as the
    grasp height, and a place approach that is not failing."""
    from mushin.data.bodies import oracle_parameters as rule_oracle

    out = rule_oracle(skill_id, observation)
    if skill_id in ("pick-box", "pick-and-place") and current is not None \
            and current.reported_size_m is not None:
        out["grasp_height_m"] = round(case.box_size_m / 2, 6)
    if skill_id == "place-box" and current is not None:
        working = [a for a in ("vertical", "angled") if a not in current.failing_approaches]
        out["approach"] = working[0] if working else "vertical"
    return out
