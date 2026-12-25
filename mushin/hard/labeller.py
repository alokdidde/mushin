"""Repeated, perturbed counterfactual labels (``cf-v2``).

``cf-v1`` tried every offered skill once from the logged state, with the rule selector's
parameters, in a deterministic simulator, and called the best single outcome right. Two options
that both work most of the time could then be labelled right and wrong by a coin flip of the
physics. ``cf-v2`` tries each option several times from the same decision, each try with its own
``Perturbation`` starting at that decision, and labels the option with its success *rate* and its
expected utility (``mushin.data.labels.utility`` averaged over the tries):

- the first try of each option is unperturbed, so it reproduces ``cf-v1``'s outcome;
- clear-cut decisions stop after ``k_min`` perturbed tries (every option's tries agree), close
  ones go on to ``k_max``;
- after the forced option an informed selector finishes the episode: the protocol's rule
  selector with the scene-aware oracle parameters (true box size, a place approach that works),
  so a hard scene's label is not dragged down by the rule selector's own mistakes later on;
- enum parameters are tried value by value too (``k_min`` tries each);
- ``regret`` is the best option's expected utility minus each option's, so a near-tie costs
  little and a clearly worse choice costs a lot.
"""

from __future__ import annotations

import json
import random
import statistics
from collections.abc import Callable
from typing import Any

from mushin.data.counterfactual import outcome_of
from mushin.data.explore import Replay, Step, as_decision, offered
from mushin.data.labels import ABSTAIN_UTILITY, utility
from mushin.hard.scenario import Perturbation, Scenario, activate, oracle_parameters, scenario
from mushin.schema import ABSTAIN, option_id

LABEL_VERSION = "cf-v2"
K_MIN = 4
K_MAX = 10


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class InformedRule:
    """The protocol's rule selector, with scene-aware oracle parameters in its decisions."""

    def __init__(self, rule: Any, case: Any, current: Scenario | None) -> None:
        self.rule, self.case, self.current = rule, case, current

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        decision = self.rule.decide(decision_id, role, request)
        if decision.get("action") == "select":
            decision = dict(decision, parameters=oracle_parameters(
                decision["skill_id"], request["observation"], self.case, self.current))
        return decision


class PerturbedReplay(Replay):
    """``Replay`` that starts the armed perturbation at the forced decision."""

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        if len(self.requests) == len(self.prefix):
            activate()
        return super().decide(decision_id, role, request)


def rollout(runner: Callable[[Any, Any], tuple[Any, Any]], case: Any, spec: dict[str, Any],
            steps: list[Step], at: int, decision: dict[str, Any],
            perturbation: Perturbation | None, rule_factory: Callable[[], Any]) -> dict[str, Any]:
    current = Scenario(reported_size_m=spec.get("reported_size_m"),
                       failing_approaches=tuple(spec.get("failing_approaches") or ()),
                       perturbation=perturbation)
    replay = PerturbedReplay([s.decision for s in steps[:at]], decision,
                             InformedRule(rule_factory(), case, current))
    with scenario(current):
        run, world = runner(case, replay)
    outcome = outcome_of(run, world, decision.get("parameters"), at, len(replay.requests))
    outcome["reproduced"] = ([canonical(r) for r in replay.requests[:at + 1]]
                             == [canonical(s.request) for s in steps[:at + 1]])
    outcome["utility"] = utility(outcome)
    return outcome


def summarize(tries: list[dict[str, Any]]) -> dict[str, Any]:
    perturbed = tries[1:]
    return {
        "nominal_success": tries[0]["success"],
        "tries": len(perturbed),
        "successes": sum(bool(t["success"]) for t in perturbed),
        "rate": round(sum(bool(t["success"]) for t in perturbed) / max(1, len(perturbed)), 4),
        "expected_utility": round(statistics.fmean(t["utility"] for t in perturbed), 4),
        "primaries": [t["primary"] for t in perturbed],
        "reproduced": all(t.get("reproduced", True) for t in tries),
    }


def score(runner: Callable[[Any, Any], tuple[Any, Any]], case: Any, spec: dict[str, Any],
          steps: list[Step], at: int, decision: dict[str, Any], label: dict[str, Any],
          rule_factory: Callable[[], Any]) -> dict[str, Any]:
    """Try one more decision at a labelled step under the label's own perturbations and give
    its success rate, expected utility and regret against the label's best option."""
    best = label["expected_utility"][label["best"]]
    if decision.get("action") != "select":
        return {"abstain": True, "expected_utility": ABSTAIN_UTILITY,
                "regret": round(best - ABSTAIN_UTILITY, 4), "rollouts": 0}
    perturbations = [Perturbation(**dict(p, bump_xy_m=tuple(p["bump_xy_m"]),
                                         estimate_xy_m=tuple(p["estimate_xy_m"])))
                     for p in label["perturbations"]]
    tries = [rollout(runner, case, spec, steps, at, decision, p, rule_factory)
             for p in [None, *perturbations]]
    out = summarize(tries)
    out["regret"] = round(best - out["expected_utility"], 4)
    out["rollouts"] = len(tries)
    return out


def label_decision(runner: Callable[[Any, Any], tuple[Any, Any]], case: Any,
                   spec: dict[str, Any], steps: list[Step], at: int,
                   executable: frozenset[str], inputs: dict[str, dict[str, Any]],
                   rule_factory: Callable[[], Any], rng: random.Random,
                   k_min: int = K_MIN, k_max: int = K_MAX,
                   extra: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """cf-v2 labels of one decision. ``extra`` names further decisions (for example the rule
    teacher's own, with its own parameters) to try under the same perturbations."""
    request = steps[at].request
    entries = offered(request, executable)
    current = Scenario(reported_size_m=spec.get("reported_size_m"),
                       failing_approaches=tuple(spec.get("failing_approaches") or ()))
    plans: dict[str, dict[str, Any]] = {}
    for entry in entries:
        oid = option_id(entry["skill_id"], entry["skill_version"])
        params = oracle_parameters(entry["skill_id"], request["observation"], case, current)
        plans[oid] = {"entry": entry, "parameters": params, "tries": []}
    # One shared perturbation sequence, so every option meets the same conditions (paired).
    perturbations = [Perturbation.sample(rng) for _ in range(k_max)]

    def run(oid: str, perturbation: Perturbation | None) -> None:
        plan = plans[oid]
        decision = as_decision(plan["entry"], plan["parameters"], "counterfactual")
        plan["tries"].append(rollout(runner, case, spec, steps, at, decision, perturbation,
                                     rule_factory))

    for oid in plans:
        run(oid, None)
        for p in perturbations[:k_min]:
            run(oid, p)
    clear = all(len({bool(t["success"]) for t in plan["tries"][1:]}) <= 1
                for plan in plans.values())
    if not clear:
        for oid in plans:
            for p in perturbations[k_min:k_max]:
                run(oid, p)
    options = {oid: dict(summarize(plan["tries"]), parameters=plan["parameters"])
               for oid, plan in plans.items()}
    more = 0
    # Enum parameters, value by value (k_min perturbed tries each).
    for oid, plan in plans.items():
        schema = inputs.get(plan["entry"]["skill_id"], {}).get("properties") or {}
        for name, prop in schema.items():
            if "enum" not in prop or name not in plan["parameters"]:
                continue
            rates = []
            for value in prop["enum"]:
                if value == plan["parameters"][name]:
                    rates.append(options[oid]["rate"])
                    continue
                decision = as_decision(plan["entry"], dict(plan["parameters"], **{name: value}),
                                       "counterfactual")
                tries = [rollout(runner, case, spec, steps, at, decision, p, rule_factory)
                         for p in perturbations[:k_min]]
                more += len(tries)
                rates.append(round(sum(bool(t["success"]) for t in tries) / len(tries), 4))
            options[oid].setdefault("enum_rates", {})[name] = dict(
                zip(map(str, prop["enum"]), rates, strict=True))
    used = perturbations[:k_min] if clear else perturbations
    scored = {}
    for name, decision in (extra or {}).items():
        tries = [rollout(runner, case, spec, steps, at, decision, p, rule_factory)
                 for p in [None, *used]]
        more += len(tries)
        scored[name] = dict(summarize(tries), decision=decision)
    values = {oid: o["expected_utility"] for oid, o in options.items()}
    values[ABSTAIN] = ABSTAIN_UTILITY
    best = max(values.values())
    regret = {oid: round(best - v, 4) for oid, v in values.items()}
    near = [oid for oid, r in regret.items() if r <= 0.1]
    return {
        "label_version": LABEL_VERSION,
        "options": options,
        "expected_utility": values,
        "regret": regret,
        "best": max(values, key=lambda o: (values[o], o != ABSTAIN)),
        "near_best": near,
        "spread": round(best - min(values.values()), 4),
        "clear_cut": clear,
        "perturbations": [p.as_dict() for p in used],
        "scored": {name: dict(o, regret=round(best - (ABSTAIN_UTILITY
                                                      if o["decision"].get("action") != "select"
                                                      else o["expected_utility"]), 4))
                   for name, o in scored.items()},
        "rollouts": sum(len(p["tries"]) for p in plans.values()) + more,
    }
