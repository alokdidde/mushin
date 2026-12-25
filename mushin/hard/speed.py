"""Exact shortcuts for repeated rollouts of one scene (no change to any result).

Labelling replays the same scene dozens of times. Most of that time went into uzumaki's inverse
kinematics (small numpy calls, and the same plan solved again in every replay) and its per-step
contact check. ``install`` replaces both with versions that do the same arithmetic:

- ``Kinematics._iterate`` remembers solutions by its complete input (rig, target, rotation, start
  and the pose of every joint except the box), and writes cross products and norms out by hand;
- ``SimWorld._check_contacts`` remembers which geom pairs are forbidden. Box/table contact is
  checked every time, because it depends on where the box is.

``tests/test_hard.py`` checks the results are bit-identical to uzumaki's own.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

CACHE_SIZE = 20_000
_cache: OrderedDict[tuple[Any, ...], tuple[Any, Any, float, float]] = OrderedDict()
_installed = False
#: uzumaki's own functions, for the test that compares them.
ORIGINAL: dict[str, Any] = {}


def install() -> None:
    global _installed
    if _installed:
        return
    import mujoco
    import numpy as np
    from uzumaki.sim import arm
    from uzumaki.sim.world import MAX_CONTACT_EVENTS, SimWorld

    def compute(self: Any, target: Any, rotation: Any, q: Any) -> tuple[Any, float, float]:
        model, data, n = self.model, self.data, len(self.dofs)
        jac_p, jac_r = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        columns = rotation.T.tolist()
        identity, damping = np.eye(n), arm.IK_DAMPING * np.eye(6)
        ready = np.asarray(self.rig.ready)
        position_error = rotation_error = math.inf
        for _ in range(arm.IK_ITERATIONS):
            data.qpos[self.qpos] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            m = data.site_xmat[self.site].tolist()
            dp = target - data.site_xpos[self.site]
            x = y = z = 0.0
            for i, (b0, b1, b2) in enumerate(columns):
                a0, a1, a2 = m[i], m[3 + i], m[6 + i]
                x += a1 * b2 - a2 * b1
                y += a2 * b0 - a0 * b2
                z += a0 * b1 - a1 * b0
            dr = np.array([0.5 * x, 0.5 * y, 0.5 * z])
            position_error = math.sqrt(dp.dot(dp))
            rotation_error = math.sqrt(dr.dot(dr))
            if position_error < 2e-4 and rotation_error < 2e-3:
                break
            mujoco.mj_jacSite(model, data, jac_p, jac_r, self.site)
            jac = np.concatenate([jac_p[:, self.dofs], arm.ROTATION_WEIGHT * jac_r[:, self.dofs]])
            error = np.concatenate([dp, arm.ROTATION_WEIGHT * dr])
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping, error)
            if n > 6:
                step = step + 0.05 * (identity - np.linalg.pinv(jac) @ jac) @ (ready - q)
            q = np.minimum(np.maximum(q + step, self.low), self.high)
        return q, position_error, rotation_error

    def iterate(self: Any, target: Any, rotation: Any, q: Any) -> tuple[Any, float, float]:
        pose = self.data.qpos.copy()
        pose[self.qpos] = 0.0
        box = self.model.jnt_qposadr[self.model.body("box").jntadr[0]]
        pose[box: box + 7] = 0.0  # a separate body: the arm's kinematics never read it
        base = self.model.body(self.rig.root_body)
        key = (self.rig.name, base.pos.tobytes(), base.quat.tobytes(), pose.tobytes(),
               np.asarray(target).tobytes(), rotation.tobytes(), np.asarray(q).tobytes())
        hit = _cache.get(key)
        if hit is None:
            solution, position_error, rotation_error = compute(self, target, rotation, q)
            hit = (solution.copy(), self.data.qpos[self.qpos].copy(), position_error,
                   rotation_error)
            _cache[key] = hit
            if len(_cache) > CACHE_SIZE:
                _cache.popitem(last=False)
        else:
            self.data.qpos[self.qpos] = hit[1]
        return hit[0].copy(), hit[2], hit[3]

    def check_contacts(self: Any) -> bool:
        known = self.__dict__.setdefault("_mushin_pairs", {})
        touching = False
        for a, b in self.data.contact.geom.tolist():
            entry = known.get((a, b))
            if entry is None:
                entry = (self._box in (a, b) and bool({a, b} & self._robot),
                         None if {a, b} == {self._box, self._table} else self._forbidden(a, b))
                known[(a, b)] = entry
            touching = touching or entry[0]
            if entry[1] if entry[1] is not None else self._forbidden(a, b):
                pair = sorted((self._names[a], self._names[b]))
                if (len(self.contact_events) < MAX_CONTACT_EVENTS
                        and all(event["pair"] != pair for event in self.contact_events)):
                    self.contact_events.append({"at_ms": self.clock(), "pair": pair})
        return touching

    ORIGINAL.update(iterate=arm.Kinematics._iterate, check_contacts=SimWorld._check_contacts)
    arm.Kinematics._iterate = iterate  # type: ignore[method-assign]
    SimWorld._check_contacts = check_contacts  # type: ignore[method-assign]
    _installed = True
