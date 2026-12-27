"""Short drawer goals, one small step at a time: scenes, trouble, teacher, records, scoring."""

import json

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("uzumaki_skills.steps")

from mushin.model.sequence import segments  # noqa: E402
from mushin.schema import validate_record  # noqa: E402
from mushin.steps import build as B  # noqa: E402
from mushin.steps import evaluate as E  # noqa: E402
from mushin.steps import policy as P  # noqa: E402
from mushin.steps import scene as S  # noqa: E402


def finish(scene, decider=None):
    return E.play(scene, decider or E.Teacher(), frames=False)


@pytest.mark.parametrize("trouble,report", [
    ("none", "done"), ("misgrasp", "done"), ("slip", "done"), ("sticky", "done"),
    ("jammed", "stuck"), ("no_match", "no_match"), ("two_match", "ambiguous"),
    ("already", "done"), ("hand", "done")])
def test_teacher_ends_each_kind_of_trouble_with_the_right_report(trouble, report):
    for k in range(4):
        scene = B.settle(S.StepScene("panda", f"mushin-train-steps-t{trouble}{k}", "open_drawer",
                                     trouble))
        if scene is None:
            continue
        row = finish(scene)
        assert row["outcome"] == report, row
        assert row["handled"], row
        return
    pytest.fail("no settled scene")


def test_the_observation_never_names_colours_sizes_or_the_meant_handle():
    world = S.StepScene("panda", "mushin-train-steps-leak", "open_drawer", "none").world(False)
    text = json.dumps(world.view())
    for word in (*S.TRAIN_COLORS, *S.NEW_COLORS, "length", "meant", "color"):
        assert word not in text


def test_a_jammed_drawer_reads_as_stuck_with_high_or_unknown_force():
    scene = B.settle(S.StepScene("panda", "mushin-train-steps-jam", "open_drawer", "jammed"))
    world = scene.world(False)
    meant = world.key["meant"]
    world.act("grab", {"object": meant})
    result = world.act("pull", {"distance_m": 0.06})
    assert result["reason"] == "stuck" and result["force"] in ("high", "unknown")


def test_records_validate_and_render_with_readings_in_the_history():
    records, summary = B.run_episode(
        B.settle(S.StepScene("panda", "mushin-train-steps-rec", "open_drawer", "slip")),
        0.0, False, {})
    assert len(records) >= 3
    for record in records:
        validate_record(record)
    text = "".join(s.value for s in segments(records[-1], B.CARDS, None, with_results=True)
                   if s.kind == "text")
    assert "force" in text and "holding" in text


def test_training_and_test_seeds_never_meet():
    train = {B.sample_scene(i, B.FAMILY).seed for i in range(200)}
    test = {B.sample_scene(i, B.TEST_FAMILY, v).seed for i in range(200) for v in B.VARIANTS}
    assert not train & test


def test_teacher_beats_the_blind_recipe_on_a_few_scenes():
    scenes = [s for _, s in E.test_scenes(1, ["familiar"])][:8]
    teacher = sum(finish(s)["handled"] for s in scenes)
    blind = sum(finish(s, E.Blind())["handled"] for s in scenes)
    assert teacher > blind


def test_values_rank_the_teacher_first_and_wrong_reports_last():
    view = {"holding": None, "hand_over": None, "person_in_workspace": False,
            "objects": {"h1": {"opening_m": 0.0, "reachable": True},
                        "h2": {"opening_m": 0.0, "reachable": True}}}
    values, best = P.values(view, [], "h2", False, "open_drawer")
    assert best["option"] == "reach" and values["reach"] == 1.0 and values["report"] == 0.0
