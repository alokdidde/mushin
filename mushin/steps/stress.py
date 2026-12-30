"""The Uzumaki end-to-end suite with some of the simulator's help taken away (Mushin side only).

The suite (uzumaki PR 55) helps every chooser in ways a real robot would not get:

- **aim**: a pointed step snaps to the nearest handle and the arm then moves to that handle's
  true place. ``aim_m`` adds a fresh error (metres, standard deviation per axis) to where the
  arm thinks the handle is, for each step; the physics decides whether the grip still holds.
- **feedback**: step results come from simulator truth. ``wrong`` is the share of results
  whose done/failed flips; ``hidden`` the share whose reason is dropped (and a failure shows
  only as "failed").
- **paused world**: nothing moves while the chooser thinks. ``bump`` is the share of steps
  before which someone nudges the meant drawer by up to ``bump_m`` (metres), after the picture
  was taken, so the chooser decided on a picture that is already out of date. Not while the
  robot holds a handle.
- **familiar scenes**: the 2,088 dev scenes were used to choose improvements. ``--split stress``
  draws fresh scenes from the suite's own scene code with a seed prefix nobody has used.

Scoring is unchanged: the suite judges the true end state. The frozen suites stay as they are:
this module patches them in its own process only, and only when asked.

    MUSHIN_STRESS="aim_m=0.01,wrong=0.1,hidden=0.2,bump=0.1" python -m mushin.steps.stress run \
        --split stress --suite e2e-drawers-v2 --scenes 600 --deciders rules ...

``MUSHIN_STRESS`` empty leaves every kind of help in place (the plain suite, on fresh scenes).
"""

from __future__ import annotations

import os
import random
import sys
import zlib
from typing import Any

#: The fresh scenes' seed prefix (``--split stress``); never used for training or tuning.
STRESS_PREFIX = "mushin-stress-e2e2"
DEFAULTS = {"aim_m": 0.0, "wrong": 0.0, "hidden": 0.0, "bump": 0.0, "bump_m": 0.03}


def settings(text: str | None = None) -> dict[str, float]:
    """``MUSHIN_STRESS`` ("aim_m=0.01,wrong=0.1") over ``DEFAULTS``."""
    out = dict(DEFAULTS)
    text = os.environ.get("MUSHIN_STRESS", "") if text is None else text
    for item in filter(None, (s.strip() for s in text.split(","))):
        name, value = item.split("=")
        if name not in out:
            raise ValueError(f"unknown stress setting {name!r}: {', '.join(out)}")
        out[name] = float(value)
    return out


def _rng(world: Any) -> random.Random:
    """One random stream per episode, the same on every run of the same scene."""
    if not hasattr(world, "_stress_rng"):
        case = world.case
        key = f"{case.request}|{case.target_drawer}|{[d.name for d in case.drawers]}"
        key += f"|{[round(float(v), 4) for d in case.drawers for v in d.chest_xy_m]}"
        world._stress_rng = random.Random(zlib.crc32(key.encode()))
    return world._stress_rng


def _bump(world: Any, rng: random.Random, most_m: float) -> None:
    """Someone nudges the meant drawer, between the picture and the step."""
    import mujoco

    case = world.case
    if not case.target_drawer or world.handle_held is not None:
        return
    drawer = world.drawer(case.target_drawer)
    if drawer.name in world.frozen_drawers:
        return
    adr = world._drawer_qpos[drawer.name]
    joint = world.model.joint(drawer.name)
    low, high = (float(x) for x in world.model.jnt_range[joint.id])
    now = float(world.data.qpos[adr])
    world.data.qpos[adr] = min(high, max(low, now + rng.uniform(-most_m, most_m)))
    world.data.qvel[int(world.model.jnt_dofadr[joint.id])] = 0.0
    mujoco.mj_forward(world.model, world.data)
    world._hold(0.2)


#: The errors in force for training data (``patch_training``): set per episode.
CURRENT = dict(DEFAULTS)


def patch_training() -> None:
    """For making training data: wrap the step runner once; each episode then sets ``CURRENT``
    (e.g. an aiming error for some episodes, none for others)."""
    from uzumaki_skills.mushin_eval import loop

    if not getattr(loop._run_step, "_mushin_stress", False):
        patch(CURRENT, always=True)


def patch(values: dict[str, float], always: bool = False) -> None:
    """Wrap the suite's step runner with the chosen errors (in this process and its forks).
    ``values`` is read at every step, so a caller may change it between episodes."""
    from uzumaki_skills.mushin_eval import loop, suite

    for prefixes in suite.SUITE_SPLITS.values():
        prefixes.setdefault("stress", STRESS_PREFIX)
    if not always and not any(values[k] for k in ("aim_m", "wrong", "hidden", "bump")):
        return
    plain = loop._run_step

    def run_step(world: Any, decision: Any) -> dict[str, Any]:
        rng = _rng(world)
        if not any(values[k] for k in ("aim_m", "wrong", "hidden", "bump")):
            return plain(world, decision)
        if values["bump"] and rng.random() < values["bump"]:
            _bump(world, rng, values["bump_m"])
        if values["aim_m"]:
            error = [rng.gauss(0.0, values["aim_m"]) for _ in range(3)]
            true_place = type(world).handle_pos

            def handle_pos(self: Any, drawer: Any) -> Any:  # where the arm thinks it is
                return true_place(self, drawer) + error

            world.handle_pos = handle_pos.__get__(world)
            try:
                entry = plain(world, decision)
            finally:
                del world.handle_pos
        else:
            entry = plain(world, decision)
        entry = dict(entry)
        if values["wrong"] and rng.random() < values["wrong"]:
            entry["done"] = not entry["done"]
            entry["reason"] = None if entry["done"] else "failed"
        elif values["hidden"] and not entry["done"] and rng.random() < values["hidden"]:
            entry["reason"] = "failed"
        return entry

    run_step._mushin_stress = True  # type: ignore[attr-defined]
    loop._run_step = run_step


def main(argv: list[str] | None = None) -> int:
    from mushin.steps.suite_data import _uzumaki

    _uzumaki()
    patch(settings())
    from uzumaki_skills.mushin_eval.__main__ import main as suite_main

    return int(suite_main(argv if argv is not None else sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

