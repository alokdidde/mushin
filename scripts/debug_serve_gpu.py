"""Why v5 decided slowly (about 4.5 s) and badly on the GPU, when the same checkpoint decides
well on the CPU: play a few dev scenes with the chooser in this process, timing each decision,
then profile one slow decision. Prints everything; run on a GPU pod.

    MUJOCO_GL=egl python scripts/debug_serve_gpu.py CHECKPOINT [cuda]
"""

from __future__ import annotations

import sys
import time

import torch

from mushin.steps import suite_data
from mushin.steps.serve import Chooser

suite_data._uzumaki()

from PIL import Image  # noqa: E402
from uzumaki_skills.mushin_eval.__main__ import _rigs  # noqa: E402
from uzumaki_skills.mushin_eval.loop import Decision, expected_answer, run_episode  # noqa: E402
from uzumaki_skills.mushin_eval.suite import build_suite  # noqa: E402

SCENES = ["panda-open-one-drawer-0", "panda-close-one-drawer-0", "panda-open-lighting-0",
          "panda-open-several-0"]


def main() -> None:
    checkpoint, device = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "cuda")
    chooser = Chooser(checkpoint, device)
    seen: list[tuple[dict, dict]] = []

    class Local:
        privileged, name = False, "local"

        def start(self, goal: str, robot: str) -> None:
            pass

        def decide(self, view: dict, images: dict, truth: dict | None) -> Decision:
            images = {"scene": Image.fromarray(images["scene"])}
            seen.append((view, images))
            started = time.perf_counter()
            answer = chooser._timed(view, images)
            print(f"  {1000 * (time.perf_counter() - started):.0f} ms {answer}", flush=True)
            if "report" in answer:
                return Decision(report=answer["report"])
            return Decision(step=answer["step"], args=answer["args"])

    robots = ["panda"]
    rigs = _rigs(robots)
    scenes = {s.scene_id: s for s in build_suite("dev", 2100, robots, None, rigs,
                                                 "e2e-drawers-v2")}
    for name in SCENES:
        scene = scenes[name]
        result = run_episode(scene, rigs["panda"], Local(), expected_answer(scene, rigs["panda"]))
        print(name, scene.family, result["request"], "->", result["outcome"], flush=True)

    print("\nthe same decisions again, now warm:", flush=True)
    for view, images in seen[:6]:
        started = time.perf_counter()
        answer = chooser._timed(view, images)
        print(f"  {1000 * (time.perf_counter() - started):.0f} ms {answer}", flush=True)

    print("\nprofile of one decision:", flush=True)
    view, images = seen[min(3, len(seen) - 1)]
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as prof:
        chooser._timed(view, images)
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25), flush=True)


if __name__ == "__main__":
    main()
