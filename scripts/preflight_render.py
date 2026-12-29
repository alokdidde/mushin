"""Before a scoring run: do pictures rendered on this machine look like the training data's?

Renders the first picture of a few dev scenes and runs Mushin's handle finder on each. Exits 21
when most pictures show no handle or look blank, so a bad machine stops the run before it costs
hours (v5's first scoring run marked no handle in almost every picture). Prints one JSON line.

    MUJOCO_GL=egl python scripts/preflight_render.py
"""

from __future__ import annotations

import json
import os
import sys
import time

from mushin.steps import suite_data

suite_data._uzumaki()

from uzumaki_skills.mushin_eval.__main__ import _rigs  # noqa: E402
from uzumaki_skills.mushin_eval.camera import SceneCamera  # noqa: E402
from uzumaki_skills.mushin_eval.loop import make_world  # noqa: E402
from uzumaki_skills.mushin_eval.suite import build_suite  # noqa: E402

from mushin.steps.finder import find_handles  # noqa: E402

SCENES = 16
MIN_SHARE = 0.8


def main() -> int:
    rigs = _rigs(["panda"])
    scenes = build_suite("dev", 2100, ["panda"], None, rigs, "e2e-drawers-v2")[::97][:SCENES]
    seen, means, started = 0, [], time.perf_counter()
    for scene in scenes:
        world = make_world(scene, rigs["panda"])
        camera = SceneCamera(world)
        picture = camera.picture()
        camera.close()
        means.append(round(float(picture.mean()), 1))
        seen += bool(find_handles(picture)) and picture.mean() > 20
    share = seen / len(scenes)
    print(json.dumps({"gl": os.environ.get("MUJOCO_GL"), "scenes": len(scenes),
                      "with_marks": share, "means": means,
                      "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    return 0 if share >= MIN_SHARE else 21


if __name__ == "__main__":
    sys.exit(main())
