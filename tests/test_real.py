"""Real-footage questions: records, identical text, mixing into training, scoring."""

import json
import shutil

import pytest

from mushin.real import droid, score
from mushin.real.leak import text_of
from mushin.schema import validate_record


def _real_dataset(tmp_path, n=24):
    Image = pytest.importorskip("PIL.Image")

    from mushin.real.droid import write_splits

    data = tmp_path / "real"
    (data / "images").mkdir(parents=True)
    deck = droid.cards()
    index = {c["skill_id"]: sha for sha, c in deck["skills"].items()}
    records, splits, info = [], {"train": [], "test": []}, []
    for i in range(n):
        q = ["outcome", "progress", "holding"][i % 3]
        a = list(droid.QUESTIONS[q]["answers"])[(i // 3) % len(droid.QUESTIONS[q]["answers"])]
        key = f"k{i:04d}"
        colour = (200, 40, 40) if a in ("succeeded", "start", "closed") else (40, 40, 200)
        for view in ("scene", "wrist"):
            Image.new("RGB", (224, 224), colour).save(data / "images" / f"{key}-{view}.jpg")
        r = droid.record(q, a, key, {v: f"images/{key}-{v}.jpg" for v in ("scene", "wrist")},
                         index)
        validate_record(r)
        records.append(r)
        split = "test" if i % 7 in (2, 5) else "train"
        splits[split].append(r["episode_id"])
        info.append({"episode_id": r["episode_id"], "split": split, "question": q, "answer": a,
                     "lab": f"lab{i % 5}", "operator": f"op{i % 7}", "droid_episode": i,
                     "frame": 0, "length": 100, "success": a == "succeeded"})
    (data / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (data / "cards.json").write_text(json.dumps(deck))
    (data / "analysis.jsonl").write_text("".join(json.dumps(x) + "\n" for x in info))
    write_splits(data, splits, 0)
    return data, records, deck


def test_records_are_valid_and_text_never_holds_the_answer(tmp_path):
    _, records, deck = _real_dataset(tmp_path)
    by_question = {}
    for r in records:
        by_question.setdefault(r["faults"]["question"], set()).add(text_of(r, deck))
    assert {q: len(t) for q, t in by_question.items()} == {q: 1 for q in droid.QUESTIONS}
    for r in records:
        assert r["labels"]["choice"].startswith(f"answer-{r['faults']['question']}-")
        assert r["options"][-1]["option_id"] == "abstain"


def test_lab_split_keeps_test_operators_out_of_training():
    pd = pytest.importorskip("pandas")
    meta = pd.DataFrame({"lab": [f"lab{i}" for i in range(40)] * 3,
                         "operator": [f"op{i % 13}" for i in range(120)]})
    test, ops = droid.lab_split(meta)
    assert test, "some labs must be held out"
    splits = [droid.split_of(r, test, ops) for _, r in meta.iterrows()]
    for (_, row), s in zip(meta.iterrows(), splits, strict=True):
        if s == "train":
            assert row["lab"] not in test and row["operator"] not in ops


def test_auroc():
    assert score.auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert score.auroc([0.5, 0.5], [False, True]) == 0.5


def test_mixed_training_and_scoring(tmp_path, small_dir):
    pytest.importorskip("torch")
    from PIL import Image

    from mushin.data.splits import build
    from mushin.train import sft

    real, _, _ = _real_dataset(tmp_path, n=48)
    sim = tmp_path / "sim"
    shutil.copytree(small_dir, sim)
    (sim / "images").mkdir()
    Image.new("RGB", (224, 224), (40, 120, 60)).save(sim / "images" / "f.jpg")
    lines = (sim / "records.jsonl").read_text().splitlines()
    with (sim / "records.jsonl").open("w") as handle:
        for line in lines:
            handle.write(json.dumps(dict(json.loads(line),
                                         frames={"scene": "images/f.jpg", "wrist": None})) + "\n")
    config = {"held_out_bodies": [], "held_out_protocols": [],
              "fractions": {"train": 1.0, "val": 0.0, "calib": 0.0, "test": 0.0}}
    (sim / "splits.json").write_text(json.dumps(build(sim, config)))
    out = tmp_path / "run"
    config = {
        "stage": "lora", "backbone": {"kind": "tiny", "hidden_size": 32, "layers": 1},
        "head_width": 32,
        "data": {"dir": str(sim), "train_splits": None, "eval_splits": "train",
                 "extra": [{"dir": str(real), "splits": ["train"], "share": 0.4}]},
        "train": {"device": "cpu", "max_steps": 40, "batch_size": 8, "lr": 3e-3,
                  "head_lr": 3e-3, "log_every": 1000, "seed": 0},
        "out": str(out),
    }
    model = sft.checkpoint.build_model(config)
    train_loader, _ = sft.loaders(config, model)
    drawn = [e.record_id.startswith("real-") for _, examples in train_loader for e in examples]
    assert 0.25 < sum(drawn) / len(drawn) < 0.55
    sft.train(config)
    result = score.score(out / "checkpoint.pt", real, batch=4, device="cpu", limit=None)
    assert set(result) >= {"real", "blank", "swapped"}
    assert result["real"]["accuracy"]["outcome"][1] > 0
