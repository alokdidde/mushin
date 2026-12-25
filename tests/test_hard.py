"""Hard scenes and cf-v2 labels; skipped unless an uzumaki checkout and MuJoCo are present."""

import json
import os
import random
from pathlib import Path

import pytest

from mushin.data import bodies as B

ROOT = Path(os.environ.get("UZUMAKI_ROOT", B.REPO / "third_party" / "uzumaki"))
pytestmark = pytest.mark.skipif(not (ROOT / "src" / "uzumaki").is_dir(), reason="no uzumaki")


def run(body, case, selector):
    from uzumaki.baseline import BASELINE_BUDGETS
    from uzumaki.sim.run import run_sim_case

    return run_sim_case(case, B.snapshot(body.name, str(ROOT.resolve())), selector=selector,
                        planner_id="t", budgets=BASELINE_BUDGETS, rig=body.rig(),
                        protocol=body.protocol)


@pytest.fixture(scope="module")
def so101():
    B.use_uzumaki(ROOT)
    from mushin.hard.build import make_scene, scene_seed

    body = B.BODIES["so101"]
    # Index 0 is a size_low scene; its geometry is reused with the faults set by each test.
    case, spec = make_scene(body, scene_seed("so101", 0))
    assert spec["family"] == "size_low"
    return body, case, spec


def test_speedups_change_nothing(so101):
    """Same evidence bundle and physics state as uzumaki's own IK and contact check."""
    from uzumaki.baseline import RULE_SELECTORS
    from uzumaki.sim import arm
    from uzumaki.sim.world import SimWorld

    from mushin.hard import speed

    body, case, _ = so101

    def result():
        r, world = run(body, case, RULE_SELECTORS[body.protocol][1]())
        return r.bundle["events"][-1]["sha256"], world.data.qpos.tobytes()

    speed.install()
    fast = arm.Kinematics._iterate, SimWorld._check_contacts
    first, cached = result(), result()
    try:
        arm.Kinematics._iterate = speed.ORIGINAL["iterate"]
        SimWorld._check_contacts = speed.ORIGINAL["check_contacts"]
        assert first == cached == result()
    finally:
        arm.Kinematics._iterate, SimWorld._check_contacts = fast


def test_faults_make_the_choice_matter(so101):
    from uzumaki.baseline import RULE_SELECTORS

    from mushin.hard.labeller import InformedRule
    from mushin.hard.scenario import Scenario, scenario

    body, case, spec = so101
    rule = RULE_SELECTORS[body.protocol][1]
    for faults in ({"reported_size_m": spec["reported_size_m"]},
                   {"failing_approaches": ("vertical",)}):
        with scenario(Scenario(**faults)):
            naive, _ = run(body, case, rule())
        with scenario(Scenario(**faults)) as s:
            informed, _ = run(body, case, InformedRule(rule(), case, s))
        assert naive.verdict["primary"] != "completed"
        assert informed.verdict["primary"] == "completed"
    # Outside a scenario the wrapped world is plain uzumaki.
    plain, _ = run(body, case, rule())
    assert plain.verdict["primary"] == "completed"


def test_label_decision(so101):
    from uzumaki.baseline import RULE_SELECTORS

    from mushin.data.explore import Explorer
    from mushin.hard.labeller import label_decision
    from mushin.hard.scenario import Scenario, scenario

    body, case, _ = so101
    spec = {"failing_approaches": ["vertical"]}
    rule = RULE_SELECTORS[body.protocol][1]
    inputs = {s.skill_id: s.inputs for s in
              B.snapshot(body.name, str(ROOT.resolve())).eligible(body.protocol)}
    explorer = Explorer(rule(), inputs, B.executable_skills(), 0.0, random.Random(0), None)
    with scenario(Scenario(failing_approaches=("vertical",))):
        run(body, case, explorer)

    def label():
        return label_decision(lambda c, s: run(body, c, s), case, spec, explorer.steps,
                              len(explorer.steps) - 1, B.executable_skills(), inputs, rule,
                              random.Random(1), k_min=2, k_max=3,
                              extra={"rule": explorer.steps[-1].teacher})

    first = label()
    assert json.dumps(first) == json.dumps(label())  # deterministic
    place = first["options"]["place-box@1"]
    assert place["reproduced"] and place["parameters"] == {"approach": "angled"}
    assert place["enum_rates"]["approach"]["vertical"] == 0.0
    assert place["rate"] > 0.5
    assert first["scored"]["rule"]["regret"] >= 0.5


def test_training_data_refuses_the_test_family(tmp_path):
    from mushin.data import generate

    with pytest.raises(SystemExit):
        generate.main(["--out", str(tmp_path), "--episodes", "1", "--family", "hardtest"])
