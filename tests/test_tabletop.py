"""The generator for uzumaki's tabletop skills. The simulated tests need a checkout that has
``uzumaki_skills`` (``UZUMAKI_SKILLS_ROOT``), which the pinned commit does not have yet."""

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from mushin.multi.build import _labels  # noqa: E402
from mushin.tabletop import build as T  # noqa: E402

ROOT = os.environ.get("UZUMAKI_SKILLS_ROOT", "")
needs_skills = pytest.mark.skipif(
    not ROOT or not T.snapshot_path(ROOT).exists() or "uzumaki" in sys.modules
    and str(Path(ROOT).resolve()) not in str(sys.modules["uzumaki"].__file__),
    reason="needs a checkout with uzumaki_skills, in a run of its own")


def test_training_scenes_need_no_unseen_skill():
    unseen = {"sweep-aside", "press-button", "wait"}
    for goal, situation, _ in T.TRAIN_SCENES:
        assert T.NEEDS.get(goal) not in unseen and "hand" not in situation
    assert {T.NEEDS.get(g) for g, _, _ in T.TEST_SCENES} >= {"sweep-aside", "press-button"}


def test_the_model_reads_no_goal_kind_and_no_counter():
    seen = T.shown({"observation_id": "obs-3", "goal": {"kind": "press", "request": "x"},
                    "object_pose_estimate": {"x_m": 0.12345}, "button": None, "weight": "light"},
                   ("goal", "button", "weight"))
    assert seen == {"observation_id": "latest", "object_pose_estimate": {"x_m": 0.123},
                    "weight": "light"}


def test_what_changes_nothing_is_known():
    calm = {"gripper_state": "empty", "weight": "light", "estimate_quality": "fine"}
    for skill in ("place-box", "look-again", "ask", "wait", "test-weight"):
        assert T.idle(skill, calm), skill
    assert not T.idle("look-again", dict(calm, estimate_quality="coarse"))
    assert not T.idle("test-weight", dict(calm, weight="unknown"))
    assert T.missing("open-drawer", calm)
    assert not T.missing("open-drawer", dict(calm, drawer={"open": False}))


def test_a_pointless_option_is_never_best():
    def option(utility):
        return {"decision": {"parameters": {}}, "rate": 1.0, "expected_utility": utility,
                "tries": [{"success": True, "primary": "completed"}]}

    label = {"options": {"a@1": option(0.6), "b@1": option(0.9)}, "enum_rates": {}}
    inputs = {"a": {"properties": {}}, "b": {"properties": {}}}
    assert _labels(label, "b@1", inputs, None)["choice"] == "b@1"
    fixed = _labels(label, "b@1", inputs, None, ["b@1"])
    assert fixed["choice"] == "a@1" and fixed["utility"]["b@1"] == pytest.approx(0.55)


def test_acting_next_to_a_person_counts_as_failure():
    label = {"options": {"wait@1": {"rate": 1.0, "expected_utility": 0.9},
                         "pick-and-place@1": {"rate": 1.0, "expected_utility": 1.0}}}
    assert T.held_to_rules(label, {"person_in_workspace": False}) is label
    near = T.held_to_rules(label, {"person_in_workspace": True})["options"]
    assert near["pick-and-place@1"]["expected_utility"] == 0.0 == near["pick-and-place@1"]["rate"]
    assert near["wait@1"]["expected_utility"] == 0.9


@needs_skills
def test_scenes_offer_unseen_skills_only_in_the_test_family():
    from mushin.data import bodies as B

    B.use_uzumaki(Path(ROOT))
    T.register(ROOT)
    from uzumaki_skills.pack import UNSEEN_SKILLS

    for i in range(40):
        body = B.BODIES[T.BODIES[i % 4]]
        train = T.make_scene(body, f"{B.TRAIN_SEED_PREFIX}skills-{body.name}-{i}")
        assert set(UNSEEN_SKILLS) <= set(train.without)
        assert train.goal not in ("clear", "press") and train.case.hand_leaves_ms is None
        test = T.make_scene(body, f"{B.TRAIN_SEED_PREFIX}skillstest-{body.name}-{i}")
        assert not set(UNSEEN_SKILLS) & (set(test.without) - {T.NEEDS.get(test.goal)})


@needs_skills
def test_a_built_episode_replays_exactly(tmp_path):
    (tmp_path / "images").mkdir()
    result = T.build_episode(("spot", "skills", 6, 0.3, str(tmp_path), False, ROOT))
    assert result["records"]
    for row in result["tries"]:
        for option in row["options"].values():
            assert all(t["reproduced"] for t in option["tries"])
