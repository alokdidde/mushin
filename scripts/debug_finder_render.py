"""Does the handle finder see the same marks in pictures rendered on this machine as in the
training data's? Renders the first picture of some dev scenes with this process's MUJOCO_GL
(egl on a GPU pod: the GPU renders) and prints each scene's marks from Mushin's finder and the
suite's, with a few pixel statistics, as JSON lines.

    MUJOCO_GL=egl python scripts/debug_finder_render.py > egl.jsonl
    MUJOCO_GL=osmesa python scripts/debug_finder_render.py > osmesa.jsonl
"""

from __future__ import annotations

import json
import os

import numpy as np

from mushin.steps import suite_data

suite_data._uzumaki()

from uzumaki_skills.mushin_eval.__main__ import _rigs  # noqa: E402
from uzumaki_skills.mushin_eval.camera import SceneCamera  # noqa: E402
from uzumaki_skills.mushin_eval.finder import find_bars  # noqa: E402
from uzumaki_skills.mushin_eval.loop import make_world  # noqa: E402
from uzumaki_skills.mushin_eval.suite import build_suite  # noqa: E402

from mushin.steps.finder import find_handles  # noqa: E402


def main() -> None:
    robots = ["panda"]
    rigs = _rigs(robots)
    scenes = build_suite("dev", 2100, robots, None, rigs, "e2e-drawers-v2")[::12][:60]
    for scene in scenes:
        world = make_world(scene, rigs["panda"])
        camera = SceneCamera(world)
        picture = camera.picture()
        camera.close()
        truth = [[round(float(x), 3) for x in world.image_uv(world.handle_pos(d))]
                 for d in world.case.drawers]
        print(json.dumps({
            "gl": os.environ.get("MUJOCO_GL"), "scene": scene.scene_id,
            "mean": [round(float(x), 1) for x in picture.reshape(-1, 3).mean(0)],
            "handles": truth,
            "mushin": [[b.colour, round(b.u, 3), round(b.v, 3)] for b in find_handles(picture)],
            "suite": [[b.colour, round(b.u, 3), round(b.v, 3)]
                      for b in find_bars(picture, grey=True)],
        }), flush=True)
    np.save(f"runs/debug/picture_{os.environ.get('MUJOCO_GL')}.npy", picture)


if __name__ == "__main__":
    main()
