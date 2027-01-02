"""DROID (CC BY 4.0, ``lerobot/droid_1.0.1``) as image-only questions for Mushin.

Three questions, each asked with the scene (exterior) and wrist cameras and nothing else:

- ``outcome``: a frame from the last 15% of an attempt: did it succeed? (DROID's
  ``is_episode_successful``; failed attempts are kept in DROID 1.0.1.)
- ``progress``: a frame anywhere in an attempt: is it near the start, the middle or the end?
- ``holding``: is the gripper closed on something? (DROID's gripper position, > 0.3 closed,
  only frames clearly open (< 0.05) or clearly closed are used.)

The text of a record is identical for every sample of the same question: a fixed task card, a
fixed question, ``gripper_state: unknown`` and no history. Language instructions are left out
on purpose: DROID's failed attempts almost never have one (0.3% against 95%), so the text would
give the answer away. Lab (``building``), operator, dates, file names and episode numbers never
reach the record text, and image file names are hashes.

Labs are split, not episodes: lab and operator alone predict success at AUROC 0.73, so the test
set holds whole labs the model never sees, and training drops every operator who also worked in
a test lab.

    python -m mushin.real.droid index --out data/real
    python -m mushin.real.droid build --out data/real --train 15000 --test 4000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = "lerobot/droid_1.0.1"
FPS = 15
CAMERAS = {"scene": "exterior_1_left", "wrist": "wrist_left"}
PROTOCOL = "real-footage-v1"
BODY = "droid-franka"
GENERATOR = "mushin.real.droid/1"
TEST_FRACTION = 0.15
SIZE = 224

INTRO = ("You are looking at footage from a real robot arm. Answer the question from the camera "
         "images alone; nothing else about the scene is given.")
QUESTIONS: dict[str, dict[str, Any]] = {
    "outcome": {
        "goal": "Question: did the robot's attempt succeed?",
        "answers": {
            "succeeded": "The attempt succeeded: the robot finished the task it was working on.",
            "failed": "The attempt failed: the robot did not finish the task it was working on.",
        },
    },
    "progress": {
        "goal": "Question: how far along is the robot's attempt?",
        "answers": {
            "start": "Near the start: the attempt has only just begun.",
            "middle": "In the middle: the attempt is under way.",
            "end": "Near the end: the attempt is finishing.",
        },
    },
    "holding": {
        "goal": "Question: is the gripper closed on something right now?",
        "answers": {
            "closed": "The gripper is closed.",
            "open": "The gripper is open.",
        },
    },
}
APPLIES = "Choose this answer when the camera images show it."


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def answer_card(question: str, answer: str) -> dict[str, Any]:
    return {"skill_id": f"answer-{question}-{answer}", "version": 1,
            "instructions": QUESTIONS[question]["answers"][answer],
            "applies_when": APPLIES, "input_schema": {"type": "object", "properties": {}}}


def cards() -> dict[str, Any]:
    skills = {}
    for q, spec in QUESTIONS.items():
        for a in spec["answers"]:
            card = answer_card(q, a)
            card["content_sha256"] = _sha(json.dumps(card, sort_keys=True))
            skills[card["content_sha256"]] = card
    tasks = {PROTOCOL: {"intro": INTRO, "goal": "Answer the question from the camera images."}}
    return {"tasks": tasks, "skills": skills}


def record(question: str, answer: str, key: str, frames: dict[str, str],
           card_index: dict[str, str]) -> dict[str, Any]:
    """One question as a ``mushin.decision/1.0`` record. ``key`` is an opaque sample id."""
    options = []
    for a in QUESTIONS[question]["answers"]:
        sid = f"answer-{question}-{a}"
        options.append({"option_id": f"{sid}@1", "kind": "skill", "skill_id": sid,
                        "skill_version": 1, "card_sha256": card_index[sid]})
    options.append({"option_id": "abstain", "kind": "abstain"})
    ids = [o["option_id"] for o in options]
    right = f"answer-{question}-{answer}@1"
    unlabelled = {"success": None, "primary": None}
    episode_id = f"real-{key}"
    return {
        "schema": "mushin.decision/1.0", "record_id": f"{episode_id}/0", "episode_id": episode_id,
        "step": 0, "body": BODY, "protocol": PROTOCOL, "seed": f"mushin-train-real-{key}",
        "faults": {"question": question},
        "task": {"protocol": PROTOCOL, "goal": QUESTIONS[question]["goal"]},
        "observation": {"observation_id": "obs-1", "gripper_state": "unknown"},
        "history": [], "frames": frames, "options": options,
        "teacher": {"option_id": right, "parameters": None},
        "taken": {"option_id": right, "parameters": None, "source": "rule"},
        "labels": {"option_outcomes": {o: dict(unlabelled) for o in ids},
                   "utility": {o: float(o == right) for o in ids}, "choice": right,
                   "choice_soft": {o: float(o == right) for o in ids}, "params": {}},
        "episode": dict(unlabelled),
        "provenance": {"uzumaki_commit": "none", "mushin_version": "0.2.0-dev",
                       "generator": GENERATOR, "label_version": "droid-1"},
    }


# ---------------------------------------------------------------- index and split


def build_index(out: Path) -> Any:
    """Per-episode table: success, length, lab, operator, video files. Cached as index.parquet."""
    import pandas as pd
    from huggingface_hub import HfFileSystem, hf_hub_download

    path = out / "index.parquet"
    if path.exists():
        return pd.read_parquet(path)
    cols = ["episode_index", "length", "data/file_index", "stats/is_episode_successful/mean"]
    for cam in CAMERAS.values():
        cols += [f"videos/observation.images.{cam}/{k}"
                 for k in ("chunk_index", "file_index", "from_timestamp")]
    meta = pd.concat([pd.read_parquet(hf_hub_download(
        REPO, f"meta/episodes/chunk-000/file-{i:03d}.parquet", repo_type="dataset"), columns=cols)
        for i in range(7)], ignore_index=True)
    meta["success"] = meta.pop("stats/is_episode_successful/mean").map(lambda a: bool(a[0] > .5))
    fs = HfFileSystem()
    import pyarrow.parquet as pq
    labs = []
    for i in sorted(meta["data/file_index"].unique()):
        with fs.open(f"datasets/{REPO}/data/chunk-000/file-{int(i):03d}.parquet") as f:
            t = pq.ParquetFile(f).read(columns=["episode_index", "building", "collector_id"])
        labs.append(t.to_pandas().drop_duplicates("episode_index"))
    meta = meta.merge(pd.concat(labs), on="episode_index", how="left")
    meta = meta.rename(columns={"building": "lab", "collector_id": "operator"})
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(path)
    return meta


def lab_split(meta: Any, fraction: float = TEST_FRACTION) -> tuple[set[str], set[str]]:
    """Test labs by hash (about ``fraction`` of labs), and the operators seen in them."""
    labs = sorted(meta["lab"].dropna().unique())
    test = {lab for lab in labs
            if int(_sha("droid-lab:" + lab)[:8], 16) / 16**8 < fraction}
    operators = set(meta[meta["lab"].isin(test)]["operator"])
    return test, operators


def split_of(row: Any, test_labs: set[str], test_operators: set[str]) -> str | None:
    if row["lab"] in test_labs:
        return "test"
    if row["operator"] in test_operators:
        return None  # dropped: an operator who also worked in a test lab
    return "train"


# ---------------------------------------------------------------- frames


def square(image: Any, size: int = SIZE) -> Any:
    from PIL import Image

    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def decode_frames(video: Path, wanted: dict[int, Any]) -> dict[int, Any]:
    """Frames ``wanted`` (frame numbers in the file) of ``video`` as square PIL images.
    LeRobot encodes with a keyframe every 2 frames, so seeking to each frame is cheap."""
    import av

    got: dict[int, Any] = {}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        for n in sorted(wanted):
            seconds = n / FPS
            container.seek(int(seconds / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.time is not None and frame.time >= seconds - 0.5 / FPS:
                    got[n] = square(frame.to_image())
                    break
    return got


# ---------------------------------------------------------------- plan


def plan_samples(meta: Any, split: str, n: int, rng: random.Random,
                 grippers: dict[int, Any] | None = None) -> list[dict[str, Any]]:
    """Choose samples for one split: outcome half (balanced success/failure), progress and
    holding a quarter each. Returns dicts with episode, frame, question and answer."""
    eps = meta[meta["split"] == split]
    succ = list(eps[eps["success"]]["episode_index"])
    fail = list(eps[~eps["success"]]["episode_index"])
    length = dict(zip(eps["episode_index"], eps["length"], strict=True))
    out: list[dict[str, Any]] = []
    n_out = n // 2
    for pool, answer in ((succ, "succeeded"), (fail, "failed")):
        for ep in rng.sample(pool, min(len(pool), n_out // 2)):
            L = length[ep]
            out.append({"episode": int(ep), "frame": rng.randint(int(.85 * (L - 1)), L - 1),
                        "question": "outcome", "answer": answer})
    pool = list(eps["episode_index"])
    for ep in rng.sample(pool, min(len(pool), n // 4)):
        L = length[ep]
        third = rng.randrange(3)
        # keep a margin around the boundaries so labels are not ambiguous
        lo, hi = [(0.0, 0.25), (0.40, 0.60), (0.75, 1.0)][third]
        frame = rng.randint(int(lo * (L - 1)), int(hi * (L - 1)))
        out.append({"episode": int(ep), "frame": frame, "question": "progress",
                    "answer": ["start", "middle", "end"][third]})
    out += [{"episode": int(ep), "question": "holding"}
            for ep in rng.sample(pool, min(len(pool), n - len(out)))]
    return out


def resolve_holding(samples: list[dict[str, Any]], grippers: dict[int, Any],
                    rng: random.Random) -> list[dict[str, Any]]:
    """Pick a clearly open or clearly closed frame (alternating) for each holding sample."""
    kept = []
    want_closed = True
    for s in samples:
        if s["question"] != "holding":
            kept.append(s)
            continue
        g = grippers.get(s["episode"])
        if g is None:
            continue
        closed = [i for i, v in enumerate(g) if v > 0.3]
        opened = [i for i, v in enumerate(g) if v < 0.05]
        pick = (closed if want_closed else opened) or (opened if want_closed else closed)
        if not pick:
            continue
        frame = rng.choice(pick)
        kept.append(dict(s, frame=frame, answer="closed" if g[frame] > 0.3 else "open"))
        want_closed = not want_closed
    return kept


def gripper_tracks(meta: Any, episodes: set[int]) -> dict[int, Any]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(meta[meta["episode_index"].isin(episodes)]["data/file_index"].unique())
    tracks: dict[int, Any] = {}
    for i in files:
        with fs.open(f"datasets/{REPO}/data/chunk-000/file-{int(i):03d}.parquet") as f:
            t = pq.ParquetFile(f).read(columns=["episode_index", "frame_index",
                                                 "observation.state.gripper_position"])
        df = t.to_pandas()
        df = df[df["episode_index"].isin(episodes)].sort_values(["episode_index", "frame_index"])
        for ep, g in df.groupby("episode_index"):
            tracks[int(ep)] = g["observation.state.gripper_position"].to_numpy()
    return tracks


# ---------------------------------------------------------------- build


def build(out: Path, n_train: int, n_test: int, files: int, seed: int,
          cache: Path, workers: int = 6) -> dict[str, Any]:
    """Sample from the first ``files`` exterior video files (and the wrist files that cover the
    same episodes), decode the frames, write records.jsonl, cards.json, splits.json, images/."""
    from huggingface_hub import hf_hub_download

    from mushin.schema import validate_record

    rng = random.Random(seed)
    meta = build_index(out)
    test_labs, test_ops = lab_split(meta)
    meta["split"] = [split_of(r, test_labs, test_ops) for _, r in meta.iterrows()]
    ext = f"videos/observation.images.{CAMERAS['scene']}/file_index"
    # Spread over the whole dataset: every k-th exterior file.
    all_files = sorted(meta[ext].unique())
    step = max(1, len(all_files) // files)
    chosen_files = set(all_files[::step][:files])
    meta = meta[meta[ext].isin(chosen_files) & (meta["length"] >= 45) & meta["split"].notna()]
    samples = (plan_samples(meta, "train", n_train, rng)
               + plan_samples(meta, "test", n_test, rng))
    holding_eps = {s["episode"] for s in samples if s["question"] == "holding"}
    samples = resolve_holding(samples, gripper_tracks(meta, holding_eps), rng)
    for s in samples:
        s["key"] = _sha(f"{seed}:{s['episode']}:{s['frame']}:{s['question']}")[:16]
    rows = meta.set_index("episode_index")

    # Group the wanted frames by video file, per camera.
    wanted: dict[tuple[str, int, int], dict[int, list[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(list))
    for s in samples:
        row = rows.loc[s["episode"]]
        for view, cam in CAMERAS.items():
            key = f"videos/observation.images.{cam}"
            chunk, index = int(row[f"{key}/chunk_index"]), int(row[f"{key}/file_index"])
            n = round(float(row[f"{key}/from_timestamp"]) * FPS) + s["frame"]
            wanted[(cam, chunk, index)][n].append((s["key"], view))

    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    frames: dict[str, dict[str, str]] = defaultdict(dict)
    def todo_of(by_frame):
        return {n: keys for n, keys in by_frame.items()
                if not all((images / f"{k}-{v}.jpg").exists() for k, v in keys)}

    def fetch(item):
        (cam, chunk, index), by_frame = item
        if not todo_of(by_frame):
            return item, None
        rel = f"videos/observation.images.{cam}/chunk-{chunk:03d}/file-{index:03d}.mp4"
        return item, Path(hf_hub_download(REPO, rel, repo_type="dataset", local_dir=cache))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(workers) as pool:  # downloads run ahead of decoding
        for ((cam, _, index), by_frame), path in pool.map(fetch, sorted(wanted.items())):
            if path is not None:
                todo = todo_of(by_frame)
                got = decode_frames(path, todo)
                for n, keys in todo.items():
                    for k, v in keys:
                        if n in got:
                            got[n].save(images / f"{k}-{v}.jpg", quality=90)
                path.unlink()
            for keys in by_frame.values():
                for k, v in keys:
                    if (images / f"{k}-{v}.jpg").exists():
                        frames[k][v] = f"images/{k}-{v}.jpg"
            print(f"{cam} file {index}: {len(by_frame)} frames", flush=True)

    deck = cards()
    card_index = {c["skill_id"]: sha for sha, c in deck["skills"].items()}
    records, splits, private = [], defaultdict(list), []
    for s in samples:
        if set(frames[s["key"]]) != set(CAMERAS):
            continue
        r = record(s["question"], s["answer"], s["key"], frames[s["key"]], card_index)
        validate_record(r)
        row = rows.loc[s["episode"]]
        split = row["split"]
        records.append(r)
        splits[split].append(r["episode_id"])
        # Kept out of the records: only for analysis (lab-grouped scores, leak checks).
        private.append({"episode_id": r["episode_id"], "split": split, "question": s["question"],
                        "answer": s["answer"], "lab": _sha("droid-lab:" + str(row["lab"]))[:10],
                        "operator": _sha("droid-op:" + str(row["operator"]))[:10],
                        "droid_episode": s["episode"], "frame": s["frame"],
                        "length": int(row["length"]), "success": bool(row["success"])})
    rng.shuffle(records)
    (out / "records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n"
                                               for r in records))
    (out / "cards.json").write_text(json.dumps(deck, indent=1, sort_keys=True))
    write_splits(out, splits, seed)
    (out / "analysis.jsonl").write_text("".join(json.dumps(p) + "\n" for p in private))
    stats = {"records": len(records),
             "by_split_question_answer": Counter(
                 f"{p['split']}/{p['question']}/{p['answer']}" for p in private),
             "labs": {k: len({p["lab"] for p in private if p["split"] == k})
                      for k in ("train", "test")},
             "test_labs_total": len(test_labs), "video_files": sorted(int(f)
                                                                      for f in chosen_files)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return stats


def write_splits(out: Path, splits: dict[str, list[str]], seed: int) -> None:
    """``splits.json`` in the ``mushin.splits/1.0`` format the trainer reads."""
    from mushin.data.splits import file_sha256

    (out / "splits.json").write_text(json.dumps({
        "format": "mushin.splits/1.0",
        "config": {"by": "lab", "test_fraction": TEST_FRACTION, "seed": seed},
        "records_sha256": file_sha256(out / "records.jsonl"),
        "decisions": {k: len(v) for k, v in sorted(splits.items())},
        "episodes": {k: sorted(v) for k, v in sorted(splits.items())}}, indent=1))


def pack(out: Path) -> Path:
    """images/ as one tar (the Hub caps a folder at 10k files)."""
    tar_path = out / "images.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(out / "images", arcname="images")
    return tar_path


def unpack(data: Path) -> None:
    tar_path = data / "images.tar"
    if tar_path.exists() and not (data / "images").exists():
        with tarfile.open(tar_path) as tar:
            tar.extractall(data, filter="data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.real.droid", description=__doc__)
    parser.add_argument("command", choices=["index", "build", "pack", "unpack"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=15000)
    parser.add_argument("--test", type=int, default=4000)
    parser.add_argument("--files", type=int, default=400, help="exterior video files to use")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=Path("droid_cache"))
    a = parser.parse_args(argv)
    if a.command == "index":
        meta = build_index(a.out)
        test, ops = lab_split(meta)
        meta["split"] = [split_of(r, test, ops) for _, r in meta.iterrows()]
        print(meta.groupby("split", dropna=False)["success"].agg(["count", "mean"]))
        print(f"labs {meta['lab'].nunique()}, test labs {len(test)}")
    elif a.command == "build":
        build(a.out, a.train, a.test, a.files, a.seed, a.cache)
    elif a.command == "pack":
        print(pack(a.out))
    else:
        unpack(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
