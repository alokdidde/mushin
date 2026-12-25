"""Several-object scenes: the text must be the same for both twins, the answers must not."""

import json
import os
import signal
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from mushin.data import bodies as B  # noqa: E402

try:
    ROOT = str(B.use_uzumaki())
except Exception:  # noqa: BLE001
    pytest.skip("needs the uzumaki checkout", allow_module_level=True)

from mushin.multi import build, leak, pairs  # noqa: E402
from mushin.multi import scene as S  # noqa: E402

PREFIX = B.TRAIN_SEED_PREFIX


def twins(seed, body="so101"):
    return S.make_pair(B.BODIES[body], seed)


@pytest.mark.parametrize("i", range(40))
def test_twins_share_what_the_text_shows_and_differ_in_the_answer(i):
    _, (a, b), _ = twins(f"{PREFIX}multi-so101-{i}")
    assert (a.positions, a.yaws, a.goal_text, a.disturbance) == (
        b.positions, b.yaws, b.goal_text, b.disturbance)
    assert a.things != b.things and a.goal != b.goal
    assert (a.goal is None or b.goal is None) == (a.kind == "absent")
    assert S.MultiScene.from_spec(json.loads(json.dumps(a.spec()))).spec() == a.spec()


def test_the_goal_words_fit_exactly_one_object():
    for i in range(150):
        _, scenes, _ = twins(f"{PREFIX}multi-panda-{i}", "panda")
        for s in scenes:
            words = s.named.removesuffix(" object")
            if s.kind == "size":
                widths = [t.width_m for t in s.things]
                pick = max(widths) if words == "largest" else min(widths)
                fits = [j for j, w in enumerate(widths) if w == pick]
            else:
                fits = [j for j, t in enumerate(s.things)
                        if words in (t.colour, t.shape, f"{t.colour} {t.shape}")]
            assert fits == ([] if s.goal is None else [s.goal]), (s.kind, s.named)


def test_held_out_looks_stay_out_of_training():
    words, colours, shapes = set(), set(), set()
    for i in range(150):
        _, scenes, _ = twins(f"{PREFIX}multi-so101-{i}")
        words.add(scenes[0].wording)
        colours |= {t.colour for s in scenes for t in s.things}
        shapes |= {t.shape for s in scenes for t in s.things}
    assert max(words) < S.TRAIN_WORDINGS
    assert not colours & set(S.HELD_OUT_COLOURS) and S.HELD_OUT_SHAPE not in shapes
    _, scenes, _ = twins(f"{PREFIX}{S.TEST_FAMILY}-so101-1")
    assert scenes[0].wording >= S.TRAIN_WORDINGS


def test_first_text_is_identical_for_both_twins():
    # 7 and 11 differed before untouched objects were reported where they were put.
    for i in range(12):
        a, b = leak.first_text((S.ARM_BODIES[i % 5], "multi", i, ROOT))
        assert leak.text_of(a) == leak.text_of(b), a["seed"]
        assert a["answer"] != b["answer"]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("multi")
    (out / "images").mkdir()
    return out, build.build_pair(("so101", "multi", 700, 0.3, str(out), False, ROOT, False))


def test_a_built_pair_replays_exactly_and_hides_the_truth(built):
    _, result = built
    assert result["records"] and result["rollouts"]
    for row in result["tries"]:
        for option in row["options"].values():
            for tried in [option, *option.get("variants", {}).values()]:
                assert all(t["reproduced"] for t in tried["tries"])
    for record in result["records"]:
        text = json.dumps(record["observation"])
        assert "obs-" not in text and "size" not in text and "z_m" not in text
        assert not any(c in text for c in S.COLOURS)


def test_labels_do_not_know_trouble_nobody_has_seen_yet():
    _, (a, _), _ = twins(f"{PREFIX}multi-so101-3")
    import dataclasses

    a = dataclasses.replace(a, failing_approaches=("vertical",),
                            disturbance={"name": "taken", "index": 0, "at_observe": 2},
                            things=[dataclasses.replace(t, slip=0.2) for t in a.things])
    before = build.NOTHING_KNOWN.scene(a)
    assert before.failing_approaches == () and before.disturbance == {"name": None}
    assert {t.slip for t in before.things} == {1.0}
    after = build.Known(picks=2, place_failed=True, event_seen=True, touched=True)
    assert after.scene(a).spec() == a.spec()
    # A grip that never holds: unknown after one miss, plain to see after two.
    assert [build.Known(n, False, True, True).misgrasps(1000) for n in (0, 1, 2)] == [0, 1, 1000]


def fake(twin, choice, named, readable=True):
    return {"step": 0, "seed": "s", "body": "so101", "task": {"goal": "g"},
            "observation": {"x": 1}, "options": [], "frames": {},
            "labels": {"choice": choice},
            "faults": {"scene": {"twin": twin, "kind": "colour"}, "readable": readable,
                       "truth": {"named_object": named}}}


def test_only_pairs_the_pictures_decide_are_scored():
    a, b = fake(0, "pick-object@1", "A"), fake(1, "pick-object@1", "B")
    assert len(pairs.scorable([a, b])) == 1
    assert pairs.scorable([a]) == []
    assert pairs.scorable([a, fake(1, "pick-object@1", "B", readable=False)]) == []
    assert pairs.scorable([fake(0, "abstain", "A"), fake(1, "abstain", "B")]) == []
    # The same answer for both twins, as without pictures, gets exactly half.
    blind = pairs.summary([(a, b)], {"blank": [("A", "A")]})
    assert blind["blank"]["accuracy"] == 0.5 and blind["blank"]["pair_accuracy"] == 0.0


def test_generate_and_leak_use_the_same_seeds_as_training():
    from mushin.data.generate import episode_seed

    assert episode_seed("multi", "so101", 3).startswith(PREFIX)
    assert Path(ROOT).exists()


def _job(number):
    if number == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    return {"records": [{"seed": f"s{number}"}], "tries": [], "number": number}


def test_a_killed_worker_loses_only_its_own_job(tmp_path, monkeypatch):
    shards = []
    monkeypatch.setattr(build, "write_shard", lambda out, i, records, tries: shards.append(
        (i, len(records))))
    done = build.run_batch(tmp_path, [1, 2, 3, 4], _job, 2, 2, "jobs", silence_s=20)
    assert sorted(r["number"] for r in done) == [1, 3, 4]
    assert shards == [(0, 2), (1, 1)] and len(build.done_seeds(tmp_path)) == 3


def _inputs_text_for(record, cards):
    from mushin.model.sequence import segments

    images = {v: "x" for v, path in record["frames"].items() if path}
    return "".join("<picture>" if s.kind == "image" else s.value
                   for s in segments(record, cards, images, None, True))


def test_the_input_check_catches_planted_answers(built):
    import copy

    from mushin.multi import inputs

    records, cards = built[1]["records"], build.card_set(ROOT)
    for record in records:
        assert inputs.text_faults(_inputs_text_for(record, cards), record, cards) == []
    record = records[0]
    planted = copy.deepcopy(record)
    planted["observation"]["objects"]["A"]["colour"] = "teal"
    assert inputs.text_faults(_inputs_text_for(planted, cards), planted, cards)
    planted = copy.deepcopy(record)
    planted["observation"]["held_object"] = "red cube"
    assert inputs.text_faults(_inputs_text_for(planted, cards), planted, cards)
    planted = copy.deepcopy(record)
    planted["observation"]["truth"] = "B"
    assert inputs.text_faults(_inputs_text_for(planted, cards), planted, cards)
    extra = _inputs_text_for(record, cards).replace("Options:", "Answer: B\nOptions:", 1)
    assert inputs.text_faults(extra, record, cards)


def test_the_input_check_catches_blank_and_swapped_pictures(tmp_path):
    import numpy as np
    from PIL import Image

    from mushin.multi import inputs

    rng = np.random.default_rng(0)
    twins = [rng.integers(0, 255, (32, 32, 3), np.uint8) for _ in range(2)]
    rows = []
    for i, pixels in enumerate(twins):
        Image.fromarray(pixels).save(tmp_path / f"{i}.png")
        rows.append({"frames": {"scene": f"{i}.png", "wrist": None},
                     "faults": {"scene": {"disturbance": {"name": None}}}})
    assert inputs.picture_faults({"scene": twins[0]}, rows[0], tmp_path, rows[1]) == []
    assert inputs.picture_faults({"scene": twins[1]}, rows[0], tmp_path, rows[1])
    assert inputs.picture_faults({"scene": np.zeros_like(twins[0])}, rows[0], tmp_path, rows[1])


def test_twins_get_the_same_target_mark():
    import mujoco

    from mushin.multi.look import decorate

    sizes = []
    for box in (0.02, 0.07):  # uzumaki draws the mark as big as the right object
        spec = mujoco.MjSpec()
        for name, size in (("table", 0.3), ("floor", 1.0), ("target_marker", box)):
            geom = spec.worldbody.add_geom()
            geom.name, geom.size = name, [size, size, 0.001]
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
        decorate(f"{PREFIX}multi-so101-1", False)(spec)
        sizes.append(tuple(spec.geom("target_marker").size))
    assert sizes[0] == sizes[1]


def test_differences_away_from_the_objects_are_counted():
    import numpy as np

    from mushin.multi.inputs import stray_pixels

    a = np.zeros((384, 384, 3), np.uint8)
    near, far = a.copy(), a.copy()
    near[180:200, 180:200], far[:6, :6] = 255, 255
    rows = ({"faults": {"truth": {"uv": {"A": [0.5, 0.5]}}}},) * 2
    assert stray_pixels(a, near, rows) == 0 and stray_pixels(a, far, rows) == 36
