"""Zero-shot test of a released Mushin model on real DROID footage (no training).

Mushin was trained only in simulation. This asks whether its P(success) head already separates
DROID's successful teleoperated attempts from its failed ones when shown real camera frames.

DROID (CC BY 4.0) comes from the LeRobot copy ``lerobot/droid_1.0.1``, which keeps the failed
episodes and an ``is_episode_successful`` flag. Each sampled episode is turned into a
``pick-place-v1`` decision (the closest task Mushin knows) at three points: the first frame
(predicting the outcome), the middle and the last frame (recognising it). The exterior camera
is the scene view and the wrist camera the wrist view, centre-cropped to a square and resized
to 224 px like the simulator frames. Only the gripper state comes from DROID; the target pose
is a fixed in-reach placeholder, and the history is empty, as in deployment.

    python scripts/droid_zero_shot.py --out runs/droid_zero_shot \
        --files 278 104 96 --per-file 70

Writes ``samples.jsonl`` (one line per episode and frame point, with every option's
P(choice) and P(success)) and a few example frames. Analyse with
``scripts/droid_zero_shot_report.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import av
import pandas as pd
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file

from mushin.model.sequence import layout_from_tags, segments
from mushin.train.checkpoint import RELEASE_CONFIG, RELEASE_WEIGHTS, build_model

REPO = "lerobot/droid_1.0.1"
FPS = 15
POINTS = {"start": 0.0, "middle": 0.5, "end": 1.0}
CAMERAS = {"scene": "exterior_1_left", "wrist": "wrist_left"}
PROTOCOL = "pick-place-v1"
#: A fixed in-reach target; DROID records no target pose for the task.
TARGET = {"x_m": 0.1, "y_m": 0.0, "yaw_deg": 0.0, "z_m": 0.022}


def fetch(path: str, root: Path) -> Path:
    return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=root))


def episodes_meta(root: Path) -> pd.DataFrame:
    cols = ["episode_index", "length", "data/file_index", "stats/is_episode_successful/mean"]
    for cam in CAMERAS.values():
        cols += [f"videos/observation.images.{cam}/{k}"
                 for k in ("chunk_index", "file_index", "from_timestamp")]
    frames = []
    for i in range(7):
        frames.append(pd.read_parquet(
            fetch(f"meta/episodes/chunk-000/file-{i:03d}.parquet", root), columns=cols))
    df = pd.concat(frames, ignore_index=True)
    df["success"] = df.pop("stats/is_episode_successful/mean").map(lambda a: bool(a[0] > 0.5))
    return df


def square(image: Image.Image, size: int = 224) -> Image.Image:
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def frame_at(container: av.container.InputContainer, seconds: float) -> Image.Image:
    stream = container.streams.video[0]
    container.seek(int(seconds / stream.time_base), stream=stream, backward=True)
    last = None
    for frame in container.decode(stream):
        last = frame
        if frame.time is not None and frame.time >= seconds - 0.5 / FPS:
            break
    return last.to_image()


def gripper_state(position: float) -> str:
    # DROID: 0 open, ~1 fully closed. Mushin's sim vocabulary is open / holding.
    return "holding" if position > 0.3 else "open"


def record_for(gripper: str, cards: dict) -> dict:
    skills = {v["skill_id"]: k for k, v in cards["skills"].items()
              if v["skill_id"] in ("pick-and-place", "pick-box", "place-box")
              and k in _PICK_PLACE_CARDS}
    options = [{"option_id": f"{s}@1", "kind": "skill", "skill_id": s, "skill_version": 1,
                "card_sha256": skills[s]} for s in ("pick-and-place", "pick-box", "place-box")]
    options.append({"option_id": "abstain", "kind": "abstain"})
    return {
        "protocol": PROTOCOL,
        "task": {"protocol": PROTOCOL, "goal": cards["tasks"][PROTOCOL]["goal"]},
        "observation": {"gripper_state": gripper, "observation_id": "obs-1",
                        "target_pose": TARGET},
        "history": [],
        "options": options,
    }


#: Skill cards the pick-place-v1 records use (from mushin-sim-decisions-v1 cards.json).
_PICK_PLACE_CARDS = {
    "fb0db4298a7783bca97030585bc2aaaa0dae44e9487551f101e128d4fe5d6ee7",
    "7b6c68d21f3d909afe8078e69a49cb5fcd8c06793ebfebbc99622801db68ae19",
    "e3cd79f87b586217a86fc41639fc3d77ed2bbf943e206615e63c0ee6def8e821",
}


def load_model(repo: str, dtype: str) -> torch.nn.Module:
    folder = Path(snapshot_download(repo, allow_patterns=[RELEASE_CONFIG, RELEASE_WEIGHTS]))
    config = json.loads((folder / RELEASE_CONFIG).read_text())
    config["backbone"]["dtype"] = dtype  # float32 is faster than bf16 on most CPUs
    model = build_model(config)
    model.load_state_dict(load_file(str(folder / RELEASE_WEIGHTS)), strict=False)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--droid", type=Path, default=Path("droid_cache"))
    parser.add_argument("--cards", type=Path, required=True,
                        help="cards.json of a Mushin sim dataset")
    parser.add_argument("--model", default="alokdidde/mushin-0.8b-v0.1")
    parser.add_argument("--files", type=int, nargs="+", default=[278, 104, 96],
                        help="exterior_1_left video file indices to sample from")
    parser.add_argument("--per-file", type=int, default=70,
                        help="successes and failures each, per video file")
    parser.add_argument("--min-length", type=int, default=45, help="frames (3 s)")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames").mkdir(exist_ok=True)
    torch.set_num_threads(torch.get_num_threads())

    meta = episodes_meta(args.droid)
    ext = f"videos/observation.images.{CAMERAS['scene']}/file_index"
    rng = random.Random(args.seed)
    chosen = []
    for f in args.files:
        group = meta[(meta[ext] == f) & (meta["length"] >= args.min_length)]
        for outcome in (True, False):
            pool = sorted(group[group["success"] == outcome]["episode_index"])
            chosen += rng.sample(pool, min(args.per_file, len(pool)))
    sample = meta[meta["episode_index"].isin(chosen)].sort_values("episode_index")

    # Per-frame fields (lab building, collector, instruction, gripper) from the data files.
    data = []
    for i in sorted(sample["data/file_index"].unique()):
        d = pd.read_parquet(fetch(f"data/chunk-000/file-{i:03d}.parquet", args.droid), columns=[
            "episode_index", "frame_index", "building", "collector_id", "language_instruction",
            "observation.state.gripper_position"])
        data.append(d[d["episode_index"].isin(chosen)])
    frames_df = pd.concat(data).set_index(["episode_index", "frame_index"]).sort_index()

    cards = json.loads(args.cards.read_text())
    model = load_model(args.model, args.dtype)
    containers: dict[tuple[str, int, int], av.container.InputContainer] = {}

    def video(cam: str, row: pd.Series) -> tuple[av.container.InputContainer, float]:
        key = f"videos/observation.images.{cam}"
        chunk, index = int(row[f"{key}/chunk_index"]), int(row[f"{key}/file_index"])
        if (cam, chunk, index) not in containers:
            path = fetch(f"{key}/chunk-{chunk:03d}/file-{index:03d}.mp4", args.droid)
            containers[(cam, chunk, index)] = av.open(str(path))
        return containers[(cam, chunk, index)], float(row[f"{key}/from_timestamp"])

    out_path = args.out / "samples.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            done.add((r["episode_index"], r["point"]))
    started = time.time()
    with out_path.open("a") as out, torch.inference_mode():
        for n, (_, row) in enumerate(sample.iterrows()):
            ep, length = int(row["episode_index"]), int(row["length"])
            first = frames_df.loc[(ep, 0)]
            for point, frac in POINTS.items():
                if (ep, point) in done:
                    continue
                index = round(frac * (length - 1))
                images = {}
                for view, cam in CAMERAS.items():
                    container, start = video(cam, row)
                    images[view] = square(frame_at(container, start + index / FPS))
                gripper = float(frames_df.loc[(ep, index), "observation.state.gripper_position"])
                record = record_for(gripper_state(gripper), cards)
                encoded = model.backbone.encode(segments(record, cards, images))
                layout = layout_from_tags(encoded.tags)
                pred = model(model.backbone.collate([encoded]), [layout])[0]
                choice = torch.softmax(pred.choice.float(), -1)
                success = torch.sigmoid(pred.success.float())
                out.write(json.dumps({
                    "episode_index": ep, "point": point, "frame_index": index,
                    "length": length, "success": bool(row["success"]),
                    "building": str(first["building"]), "collector": str(first["collector_id"]),
                    "instruction": str(first["language_instruction"]),
                    "gripper_position": gripper, "gripper_state": record["observation"][
                        "gripper_state"],
                    "video_file": int(row[ext]),
                    "p_choice": {o: round(float(p), 5)
                                 for o, p in zip(layout.option_ids, choice, strict=True)},
                    "p_success": {o: round(float(p), 5)
                                  for o, p in zip(layout.option_ids, success, strict=True)
                                  if o != "abstain"},
                }) + "\n")
                out.flush()
                if n % 25 == 0:
                    for view, image in images.items():
                        image.save(args.out / "frames" / f"{ep}-{point}-{view}.jpg", quality=90)
            if n % 10 == 0:
                print(f"{n + 1}/{len(sample)} episodes, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
