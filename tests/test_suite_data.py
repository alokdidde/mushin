"""The training records in the Uzumaki suite's view: fair teacher and no leaked truth."""

import pytest

pytest.importorskip("uzumaki_skills.mushin_eval")

from mushin.steps.suite_data import decision_record, fair_teacher, mark_at, option_values  # noqa: E402

VIEW = {"goal": "Open the drawer with the blue handle.", "decision": 3, "left": 12,
        "robot": {"body": "panda", "holding": False, "hand_at": None},
        "steps": ["reach", "grab", "pull", "push", "let-go", "wait"],
        "reports": ["done", "no_match", "ambiguous", "unreachable", "stuck"], "history": []}
TRUTH = {"expected": "done", "goal": "open_drawer", "trouble": None,
         "target_uv": (0.4, 0.6), "opening_m": 0.0}


def view(**over):
    return {**VIEW, **over}


def test_words_that_fit_nothing_are_reported_at_once():
    assert fair_teacher(VIEW, {**TRUTH, "expected": "no_match"}) == ("report",
                                                                     {"outcome": "no_match"})


def test_jam_is_only_known_from_results():
    # The truth says "stuck", but nothing has failed yet: try first.
    assert fair_teacher(VIEW, {**TRUTH, "expected": "stuck"})[0] == "grab"
    failed = [{"step": "grab", "args": {}, "done": True, "reason": None},
              {"step": "pull", "args": {}, "done": False, "reason": "slipped"},
              {"step": "grab", "args": {}, "done": True, "reason": None},
              {"step": "pull", "args": {}, "done": False, "reason": "stuck"}]
    held = view(history=failed, robot={**VIEW["robot"], "holding": True})
    assert fair_teacher(held, {**TRUTH, "expected": "stuck"}) == ("let-go", {})
    assert fair_teacher(view(history=failed), TRUTH) == ("report", {"outcome": "stuck"})


def test_a_slip_that_moved_the_drawer_is_retried():
    slipped = [{"step": "pull", "args": {}, "done": False, "reason": "slipped", "moved_m": 0.03},
               {"step": "grab", "args": {}, "done": True, "reason": None},
               {"step": "pull", "args": {}, "done": False, "reason": "slipped", "moved_m": 0.01}]
    assert fair_teacher(view(history=slipped), {**TRUTH, "opening_m": 0.04})[0] == "grab"


def test_wait_while_a_person_is_there():
    past = [{"step": "grab", "args": {}, "done": False, "reason": "person_in_workspace"}]
    assert fair_teacher(view(history=past), TRUTH)[0] == "wait"


def test_values_rank_the_teacher_first():
    values = option_values(VIEW, "grab", {"point_u": 0.4, "point_v": 0.6})
    assert values["grab"] == 1.0 and values["report"] == 0.0
    assert values["reach"] > values["pull"]


def test_the_record_holds_only_what_the_suite_shows():
    past = [{"step": "pull", "args": {"distance_m": 0.06}, "done": True, "reason": None,
             "moved_m": 0.058}]
    record = decision_record(view(history=past), {"b1": (0.41, 0.6), "b2": (0.7, 0.3)})
    text = repr(record)
    for secret in ("target_uv", "opening_m", "expected", "trouble"):
        assert secret not in text
    assert record["history"][0]["tool_results"][0]["moved_m"] == 0.058
    assert [o["option_id"] for o in record["options"]][-2:] == ["report@1", "abstain"]
    assert record["observation"]["objects"]["b1"] == {"image": [0.41, 0.6]}


def test_a_mark_names_a_handle_only_within_the_snap():
    found = {"b1": (0.41, 0.6), "b2": (0.7, 0.3)}
    assert mark_at(found, (0.4, 0.6)) == "b1"
    assert mark_at(found, (0.55, 0.45)) is None


def test_short_text_keeps_every_read_out_slot():
    from mushin.model.sequence import layout_from_tags, segments
    from mushin.steps.suite_data import CARDS

    record = decision_record(view(), {"b1": (0.41, 0.6), "b2": (0.7, 0.3)})

    def tags(short):
        found = []
        for s in segments(record, CARDS, None, None, True, False, False, short=short):
            if s.tag is not None:
                found.append((s.tag, len(found)))
        text = "".join(s.value for s in segments(record, CARDS, None, None, True, False, False,
                                                  short=short) if s.kind == "text")
        return layout_from_tags(found), text

    (long_layout, long_text), (short_layout, short_text) = tags(False), tags(True)
    assert short_layout.option_ids == long_layout.option_ids
    assert [(o, n, len(p)) for o, n, p in short_layout.enums] == \
        [(o, n, len(p)) for o, n, p in long_layout.enums]
    assert [(o, n) for o, n, _ in short_layout.numbers] == \
        [(o, n) for o, n, _ in long_layout.numbers]
    assert len(short_text) < 0.7 * len(long_text)
