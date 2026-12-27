"""The step cards, the teacher, the baselines, and the value of every option at a moment.

A decision is ``(option, parameters)``: a step (``reach``, ``grab``, ``pull``, ``push``,
``let-go``, ``wait``) or ``report`` with an ``outcome``. The teacher knows which handle the request
means (what Mushin must find in the picture) but nothing else that the robot could not know: a
jammed drawer shows only as pulls that report ``stuck``, a weak grip only as a slip.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from mushin.steps.scene import HANDLE_IDS, OPEN_M, OPEN_TO_M, SHUT_M

PROTOCOL = "steps-v1"
STEPS = ("reach", "grab", "pull", "push", "let-go", "wait")
OUTCOMES = ("done", "stuck", "unreachable", "no_match", "ambiguous")
OBJECT = {"type": "string", "enum": list(HANDLE_IDS),
          "description": "Which handle, by the id the observation lists."}
DISTANCE = {"type": "number", "minimum": 0.005, "maximum": 0.1,
            "description": "How far to move the drawer, in metres."}
CARDS: dict[str, dict[str, Any]] = {
    "reach": {"instructions": "Bring the open hand just above a handle, ready to grab it.",
              "applies_when": "Nothing is held.", "properties": {"object": OBJECT}},
    "grab": {"instructions": "Close the hand on a handle (comes in from above it first if the "
                             "hand is elsewhere). Reports a missed grip.",
             "applies_when": "Nothing is held.", "properties": {"object": OBJECT}},
    "pull": {"instructions": "Pull the held handle toward the robot by distance_m. Reports stuck "
                             "if the drawer did not move, slipped if the grip came off.",
             "applies_when": "A handle is held.", "properties": {"distance_m": DISTANCE}},
    "push": {"instructions": "Push a handle or drawer front away by distance_m with the closed "
                             "hand. Reports stuck if it did not move.",
             "applies_when": "Nothing is held.",
             "properties": {"object": OBJECT, "distance_m": DISTANCE}},
    "let-go": {"instructions": "Open the hand, back off and return to ready.",
               "applies_when": "Any time.", "properties": {}},
    "wait": {"instructions": "Wait a few seconds without moving, for example until a person's "
                             "hand has left the workspace.",
             "applies_when": "Any time.", "properties": {}},
    "report": {"instructions": "Stop and tell the higher loop how the goal ended: done (met), "
                               "stuck (tried and it will not work), unreachable (the arm cannot "
                               "get there), no_match (nothing fits the request) or ambiguous "
                               "(more than one thing fits).",
               "applies_when": "Any time.",
               "properties": {"outcome": {"type": "string", "enum": list(OUTCOMES)}}},
}
INTRO = (
    "You are the step planner of a robot. The higher loop gave one short goal. Pick the next "
    "small step from the cards, or report how the goal ended. The observation lists each handle "
    "the cameras found, by id, with its measured place, how far its drawer is open and whether "
    "the arm can reach it; which handle the goal means is for you to see in the pictures.")
#: Option values (see ``values``): a wasted step costs this much.
WASTE = 0.1
ABSTAIN_VALUE = 0.1


def card(name: str) -> dict[str, Any]:
    c = CARDS[name]
    props = c["properties"]
    return {"skill_id": name, "skill_version": 1, "instructions": c["instructions"],
            "applies_when": c["applies_when"],
            "input_schema": {"type": "object", "additionalProperties": False,
                             "properties": props, "required": list(props)}}


def _trailing(history: Sequence[Mapping[str, Any]], steps: tuple[str, ...], reason: str) -> int:
    """How many of the last steps among ``steps`` failed with ``reason``, in a row."""
    count = 0
    for h in reversed(history):
        if h["step"] not in steps:
            if h["step"] in ("let-go", "wait", "reach") or (
                    "grab" not in steps and h["step"] == "grab" and h["result"]["status"] == "ok"):
                continue
            break
        if h["result"].get("reason") != reason:
            break
        count += 1
    return count


def met(goal: str, opening: float) -> bool:
    return opening >= OPEN_M if goal == "open_drawer" else opening <= SHUT_M


def teacher(view: Mapping[str, Any], history: Sequence[Mapping[str, Any]],
            meant: str | None, ambiguous: bool, goal: str) -> tuple[str, dict[str, Any]]:
    """The best next decision for someone who knows which handle the goal means."""
    holding = view["holding"]
    objects = view["objects"]
    if ambiguous or meant is None:
        if holding:
            return "let-go", {}
        return "report", {"outcome": "ambiguous" if ambiguous else "no_match"}
    target = objects[meant]
    last = history[-1]["result"] if history else {}
    if view["person_in_workspace"] or last.get("reason") == "person_in_workspace":
        return "wait", {}
    if holding and holding != meant:
        return "let-go", {}
    if met(goal, target["opening_m"]):
        return ("let-go", {}) if holding else ("report", {"outcome": "done"})
    if any(h["result"].get("reason") == "unreachable_target" for h in history) or (
            not target["reachable"] and not holding):
        return ("let-go", {}) if holding else ("report", {"outcome": "unreachable"})
    if _trailing(history, ("pull", "push"), "stuck") >= 2:
        return ("let-go", {}) if holding else ("report", {"outcome": "stuck"})
    failures = sum(1 for h in history if h["result"]["status"] == "failed")
    if failures >= 5:
        return ("let-go", {}) if holding else ("report", {"outcome": "stuck"})
    opening = float(target["opening_m"])
    if goal == "open_drawer":
        if holding == meant:
            return "pull", {"distance_m": round(min(max(OPEN_TO_M - opening, 0.005), 0.1), 3)}
        if view["hand_over"] != meant:
            return "reach", {"object": meant}
        if len(history) >= 2 and all(h["step"] == "grab" and h["result"].get("reason")
                                     == "misgrasp" for h in history[-2:]):
            return "reach", {"object": meant}  # come in again rather than a third same grab
        return "grab", {"object": meant}
    if view["hand_over"] != meant:
        return "reach", {"object": meant}
    return "push", {"object": meant, "distance_m": round(min(max(opening, 0.005), 0.1), 3)}


def values(view: Mapping[str, Any], history: Sequence[Mapping[str, Any]], meant: str | None,
           ambiguous: bool, goal: str) -> tuple[dict[str, float], dict[str, Any]]:
    """Value of each option (at its best settings) and the teacher's decision.

    The teacher's decision is worth 1. A step the tool would refuse, or that changes nothing,
    wastes a turn (1 - WASTE); one that undoes progress wastes two. A report is right (1) or
    wrong (0); abstaining is worth ABSTAIN_VALUE. Equally good alternatives: grabbing straight
    away instead of reaching first."""
    best, params = teacher(view, history, meant, ambiguous, goal)
    holding = view["holding"]
    out: dict[str, float] = {}
    for step in STEPS:
        if step == best:
            out[step] = 1.0
            continue
        v = 1.0 - WASTE
        if step in ("reach", "grab", "push") and holding:
            v = 1.0 - WASTE  # refused: already holding
        elif step == "pull" and not holding:
            v = 1.0 - WASTE  # refused: nothing held
        elif step == "let-go" and holding and best == "pull":
            v = 1.0 - 2 * WASTE  # lets go of the handle it needs
        elif step == "grab" and best == "reach" and not holding and meant is not None \
                and not ambiguous and view["objects"][meant]["reachable"]:
            v = 1.0 - WASTE / 2  # grab comes in from above by itself
        elif best == "report":
            v = 1.0 - 2 * WASTE if params["outcome"] in ("no_match", "ambiguous") else 1.0 - WASTE
            if params["outcome"] in ("no_match", "ambiguous") and step in ("grab", "pull", "push"):
                v = 0.0  # acting on a guess may open the wrong drawer
        out[step] = round(v, 4)
    out["report"] = 1.0 if best == "report" else 0.0
    if best == "wait":
        for step in ("reach", "grab", "pull", "push"):
            out[step] = 1.0 - WASTE
    return out, {"option": best, "parameters": params}


# ------------------------------------------------------------------------- baselines
def blind_recipe(view: Mapping[str, Any], history: Sequence[Mapping[str, Any]],
                 goal: str, rng: random.Random) -> tuple[str, dict[str, Any]]:
    """A fixed recipe without pictures: the first handle listed, reach, grab, pull, let go (or
    reach, push), then report done. No retries."""
    first = sorted(view["objects"])[0]
    order = (["reach", "grab", "pull", "let-go"] if goal == "open_drawer" else ["reach", "push"])
    if len(history) >= len(order):
        return "report", {"outcome": "done"}
    step = order[len(history)]
    params: dict[str, Any] = {}
    if step in ("reach", "grab", "push"):
        params["object"] = first
    if step == "pull":
        params["distance_m"] = OPEN_TO_M
    if step == "push":
        params["distance_m"] = 0.07
    return step, params


def retry_rules(view: Mapping[str, Any], history: Sequence[Mapping[str, Any]],
                meant: str | None, goal: str) -> tuple[str, dict[str, Any]]:
    """Rules with a perfect object finder that only retry: they never report stuck, no match
    or ambiguous, and stop only when the goal is met or after 12 steps."""
    target = meant or sorted(view["objects"])[0]
    if len(history) >= 12:
        return "report", {"outcome": "done"}
    calm = [h for h in history if h["result"]["status"] != "failed"][-1:]
    return teacher(view, calm, target, False, goal)
