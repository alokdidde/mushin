"""Why v5 decides differently on the GPU than on the CPU (after grab, pull, let-go it lets go
again on the GPU and reports done on the CPU). Plays one dev scene with the CPU chooser, then
asks each variant the same questions: GPU as served (bf16, padded to 256 tokens), GPU in fp32,
GPU without padding, GPU in bf16 without the mark comparison. Prints each answer.

    MUJOCO_GL=egl python scripts/debug_serve_gpu.py CHECKPOINT
"""

from __future__ import annotations

import contextlib
import sys

from mushin.steps import serve, suite_data

suite_data._uzumaki()

from PIL import Image  # noqa: E402
from uzumaki_skills.mushin_eval.__main__ import _rigs  # noqa: E402
from uzumaki_skills.mushin_eval.loop import Decision, expected_answer, run_episode  # noqa: E402
from uzumaki_skills.mushin_eval.suite import build_suite  # noqa: E402

SCENES = ["panda-open-one-drawer-0", "panda-open-several-0"]


def short(answer: dict) -> str:
    return str({k: v for k, v in answer.items() if k not in ("model_ms",)})


def main() -> None:
    checkpoint = sys.argv[1]
    cpu = serve.Chooser(checkpoint, "cpu")
    gpu = serve.Chooser(checkpoint, "cuda")
    seen: list[tuple[dict, dict]] = []

    class Local:
        privileged, name = False, "local"

        def start(self, goal: str, robot: str) -> None:
            pass

        def decide(self, view: dict, images: dict, truth: dict | None) -> Decision:
            images = {"scene": Image.fromarray(images["scene"])}
            seen.append((view, images))
            answer = cpu._timed(view, images)
            if "report" in answer:
                return Decision(report=answer["report"])
            return Decision(step=answer["step"], args=answer["args"])

    rigs = _rigs(["panda"])
    scenes = {s.scene_id: s for s in build_suite("dev", 2100, ["panda"], None, rigs,
                                                 "e2e-drawers-v2")}
    for name in SCENES:
        scene = scenes[name]
        result = run_episode(scene, rigs["panda"], Local(), expected_answer(scene, rigs["panda"]))
        print(name, result["request"], "-> (CPU)", result["outcome"], flush=True)

    plain_autocast = __import__("mushin.train.sft", fromlist=["autocast"]).autocast
    plain_padded = serve.padded
    for k, (view, images) in enumerate(seen):
        print(f"\ndecision {k + 1}, history {len(view.get('history', []))}", flush=True)
        print("  cpu fp32         ", short(cpu._timed(view, images)), flush=True)
        print("  gpu as served    ", short(gpu._timed(view, images)), flush=True)
        import mushin.train.sft as sft
        sft.autocast = lambda device: contextlib.nullcontext()
        print("  gpu fp32         ", short(gpu._timed(view, images)), flush=True)
        sft.autocast = plain_autocast
        serve.padded = lambda batch, pad_id: plain_padded(batch, pad_id, 1)
        print("  gpu no padding   ", short(gpu._timed(view, images)), flush=True)
        serve.padded = plain_padded
        compare = gpu.model.head.match.compare
        gpu.model.head.match.compare = None
        print("  gpu no compare   ", short(gpu._timed(view, images)), flush=True)
        gpu.model.head.match.compare = compare


if __name__ == "__main__":
    main()
