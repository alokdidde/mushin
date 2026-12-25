"""Model, losses and calibration on CPU with tiny backbones (no downloads)."""

import json
import shutil

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from mushin.model.backbone import build_backbone  # noqa: E402
from mushin.model.head import MushinModel  # noqa: E402
from mushin.model.sequence import layout_from_tags, segments  # noqa: E402
from mushin.schema import ABSTAIN  # noqa: E402
from mushin.train import calibrate, sft  # noqa: E402
from mushin.train.data import make_example  # noqa: E402
from mushin.train.losses import decision_loss  # noqa: E402


def with_frames(tmp_path, small_dir, small_records):
    """A copy of the fixture with a synthetic scene frame on every record."""
    from PIL import Image

    data = tmp_path / "data"
    shutil.copytree(small_dir, data)
    (data / "images").mkdir()
    Image.new("RGB", (224, 224), (40, 120, 60)).save(data / "images" / "f.jpg")
    with (data / "records.jsonl").open("w") as handle:
        for record in small_records:
            record = dict(record, frames={"scene": "images/f.jpg", "wrist": None})
            handle.write(json.dumps(record) + "\n")
    return data


def test_layout_marks_every_option_and_parameter(small_records):
    cards = json.loads(
        (__import__("pathlib").Path(__file__).parent / "fixtures/m0_small/cards.json").read_text()
    )
    record = small_records[0]
    segs = segments(record, cards)
    tags = [(s.tag, i) for i, s in enumerate(segs) if s.tag]
    layout = layout_from_tags(tags)
    assert sorted(layout.option_ids) == sorted(o["option_id"] for o in record["options"])
    assert ABSTAIN in layout.option_ids and layout.decide == len(segs) - 1


@pytest.mark.parametrize("kind", ["tiny", "tiny_qwen35"])
def test_forward_backward_with_images(tmp_path, small_dir, small_records, kind):
    data = with_frames(tmp_path, small_dir, small_records)
    cards = json.loads((data / "cards.json").read_text())
    backbone = build_backbone({"kind": kind})
    model = MushinModel(backbone, 32)
    records = [json.loads(line) for line in (data / "records.jsonl").read_text().splitlines()]
    examples = [make_example(r, cards, backbone, data) for r in records[:3]]
    assert all(sum(e.encoded.image_mask) > 0 for e in examples)
    batch = backbone.collate([e.encoded for e in examples])
    predictions = model(batch, [e.layout for e in examples])
    loss, parts = decision_loss(predictions, [e.targets for e in examples])
    loss.backward()
    assert torch.isfinite(loss) and parts["choice"] > 0
    assert all(p.choice.shape[0] == len(e.layout.option_ids)
               for p, e in zip(predictions, examples, strict=True))


def test_sft_learns_and_calibrates(tmp_path, small_dir, small_records):
    data = with_frames(tmp_path, small_dir, small_records)
    from mushin.data.splits import build

    config = {"held_out_bodies": [], "held_out_protocols": [],
              "fractions": {"train": 0.0, "val": 0.0, "calib": 1.0, "test": 0.0}}
    (data / "splits.json").write_text(json.dumps(build(data, config)))
    out = tmp_path / "run"
    config = {
        "stage": "lora", "backbone": {"kind": "tiny", "hidden_size": 32, "layers": 1},
        "head_width": 32,
        "data": {"dir": str(data), "train_splits": None, "eval_splits": "train"},
        "train": {"device": "cpu", "max_steps": 60, "batch_size": 8, "lr": 3e-3,
                  "head_lr": 3e-3, "log_every": 1000, "seed": 0},
        "out": str(out),
    }
    first = sft.evaluate(*_model_and_loader(config))
    summary = sft.train(config)
    assert summary["eval"]["choice"]["soft_nll"] < first["choice"]["soft_nll"]
    assert calibrate.main(["--checkpoint", str(out / "checkpoint.pt"), "--data", str(data),
                           "--device", "cpu"]) == 0
    report = json.loads((out / "calibration.json").read_text())
    assert report["after"]["choice"]["nll"] <= report["before"]["choice"]["nll"] + 1e-6

    from mushin.export import release
    from mushin.train import checkpoint

    assert release.main([str(out / "checkpoint.pt"), str(tmp_path / "release")]) == 0
    loaded = checkpoint.load_pretrained(tmp_path / "release")
    reference = checkpoint.load_for_inference(out / "checkpoint.pt")
    assert torch.equal(loaded.head.choice_temperature, reference.head.choice_temperature)
    assert sft.evaluate(*_model_and_loader_for(loaded, config)) == \
        sft.evaluate(*_model_and_loader_for(reference, config))


def _model_and_loader(config):
    from mushin.train import checkpoint

    return _model_and_loader_for(checkpoint.build_model(config), config)


def _model_and_loader_for(model, config):
    _, loader = sft.loaders(config, model)
    return model, loader, "cpu"


@pytest.mark.parametrize("kind", ["tiny", "tiny_qwen35"])
def test_object_patches_repeat_the_picture_at_each_object(kind):
    """The input beside an object's name is the picture's own token at that object's position,
    and without the option the input is the one v0.1 was trained on."""
    from PIL import Image

    from mushin.model.sequence import segments

    record = {
        "protocol": "t", "task": {"goal": "Pick the red one."}, "history": [],
        "observation": {"held_object": None, "objects": {
            "A": {"image": [0.1, 0.9], "x_m": 0.1}, "B": {"image": [1.0, 0.0], "x_m": 0.2}}},
        "options": [{"option_id": "pick", "card_sha256": "c", "kind": "skill"}],
    }
    cards = {"tasks": {"t": {"intro": "Plan."}}, "skills": {"c": {
        "instructions": "Pick.", "applies_when": "Always.",
        "input_schema": {"properties": {"object": {"enum": ["A", "B"]}}}}}}
    image = Image.effect_noise((64, 64), 90).convert("RGB")
    backbone = build_backbone({"kind": kind, "object_patches": True}).eval()
    encoded = backbone.encode(segments(record, cards, {"scene": image}, patches=True))
    rows, columns = backbone.grid(encoded.images[0])
    first = encoded.image_mask.index(1)
    corner = {"A": first + (rows - 1) * columns, "B": first + columns - 1}
    assert [source for _, source in encoded.patches] == [corner[n] for n in "ABAB"]

    seen = {}
    layers = backbone.encoder if kind == "tiny" else backbone.model.language_model
    layers.layers[0].register_forward_pre_hook(lambda _, args: seen.update(x=args[0]))
    batch = backbone.collate([encoded, encoded])
    with torch.no_grad():
        backbone(batch)
    for row in range(2):
        for slot, source in encoded.patches:
            assert torch.equal(seen["x"][row, slot], seen["x"][row, source])
    assert not torch.equal(seen["x"][0, encoded.patches[0][0]], seen["x"][0, encoded.patches[1][0]])

    plain = segments(record, cards, {"scene": image})
    assert not any(s.kind == "patch" for s in plain) and plain[1].value == "Scene camera: "
    # The head scores each object by its own patch, and a change in the picture reaches the answer.
    from mushin.model.head import MushinModel
    from mushin.model.sequence import layout_from_tags

    model = MushinModel(backbone).eval()
    layout = layout_from_tags(encoded.tags)
    assert layout.looks == {(0, "object"): {0: encoded.patches[2][0], 1: encoded.patches[3][0]}}
    prediction = model(backbone.collate([encoded]), [layout])[0]
    prediction.enums[0][2][0].backward(retain_graph=True)
    prediction.choice[0].backward()
    assert model.head.match.key.weight.grad.abs().sum() > 0
    assert model.head.match.none[1].weight.grad.abs().sum() > 0
    # No picture, no patch: nothing stands in for what the camera did not see.
    assert not any(s.kind == "patch" for s in segments(record, cards, None, patches=True))


@pytest.mark.parametrize("kind", ["tiny", "tiny_qwen35"])
def test_pointing_reads_no_object_list_and_learns_from_records_and_photos(tmp_path, kind):
    from PIL import Image

    from mushin.model.head import MushinModel
    from mushin.multi.pairs import MISSED, answer
    from mushin.train.data import collate, make_example
    from mushin.train.losses import decision_loss

    Image.effect_noise((64, 64), 90).convert("RGB").save(tmp_path / "scene.png")
    outcome = {"success": True}
    record = {
        "record_id": "r", "protocol": "t", "task": {"goal": "Pick the red one."},
        "history": [{"step": 0, "option_id": "pick", "parameters": {"object": "B"},
                     "tool_results": []}],
        "observation": {"held_object": None, "objects": {
            "A": {"image": [0.1, 0.9], "x_m": 0.1}, "B": {"image": [0.9, 0.1], "x_m": 0.2}}},
        "options": [{"option_id": "pick", "card_sha256": "c", "kind": "skill"},
                    {"option_id": "abstain", "kind": "abstain"}],
        "frames": {"scene": "scene.png", "wrist": None},
        "faults": {"truth": {"named_object": "B", "held": None, "visible_px": {"scene": {"B": 90}},
                             "uv": {"A": [0.1, 0.9], "B": [0.9, 0.1]}}},
        "labels": {"choice": "pick", "choice_soft": {"pick": 0.9, "abstain": 0.1}, "params": {},
                   "option_outcomes": {"pick": outcome, "abstain": {"success": None}}},
    }
    cards = {"tasks": {"t": {"intro": "Objects are listed by id."}}, "skills": {"c": {
        "instructions": "Pick.", "applies_when": "Always.",
        "input_schema": {"properties": {"object": {"enum": ["A", "B"]}}}}}}
    photo = {"record_id": "p", "photo": "scene.png", "goal": "the dog",
             "boxes": [[0.0, 0.0, 0.5, 0.5]]}
    backbone = build_backbone({"kind": kind, "pointing": True})
    model = MushinModel(backbone)
    examples = [make_example(r, cards, backbone, tmp_path) for r in (record, photo)]
    if kind == "tiny":
        text = "".join(chr(i - 4) for i in examples[0].encoded.input_ids if i >= 4)
        assert '"objects"' not in text and '"B"' not in text and "x_m" not in text
    assert examples[0].targets.point.tolist() == [False, True, False, False, False]
    assert examples[1].targets.point.tolist() == [True, False, False, False, False]
    batch, _ = collate(backbone)(examples)
    predictions = model(batch, [e.layout for e in examples])
    assert [len(p.point) for p in predictions] == [5, 5] and predictions[1].option_ids == []
    loss, parts = decision_loss(predictions, [e.targets for e in examples])
    loss.backward()
    assert parts["point"] > 0 and model.head.match.key.weight.grad.abs().sum() > 0

    chosen = predictions[0]
    chosen.choice = torch.tensor([1.0, 0.0])
    for token, wanted in ((1, "B"), (2, "A"), (0, MISSED)):
        chosen.point = torch.nn.functional.one_hot(torch.tensor(token), 5).float()
        record["faults"]["truth"]["uv"] = {"A": [0.25, 0.75], "B": [0.75, 0.25]}
        if wanted == MISSED:
            record["faults"]["truth"]["uv"] = {"B": [3.0, 3.0]}
        assert answer(chosen, cards, record) == wanted
