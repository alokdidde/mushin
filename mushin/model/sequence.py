"""Render a decision record as one token sequence with marked read-out positions.

The sequence holds the task card, the observation, recent history, the camera frames and then
every option (skills with their cards, and abstain), each ending at a marked token; a skill's
parameters follow it as marked slots (one per number, one per enum value). A final ``Decide``
token is the decision read-out. Options are shuffled during training so the head cannot learn
their order.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mushin.schema import ABSTAIN

#: What a pointing model reads instead of the object list.
POINTING_INTRO = (
    "You are the planner of a robot-arm harness for a tabletop task. Find the object the goal "
    "names in the scene picture.")
ABSTAIN_TEXT = "abstain: do not run any skill now and hand the decision back to the harness."


@dataclass
class Segment:
    kind: str  # "text", "image" or "patch"
    #: Text, a PIL image, or for a patch (camera view, u, v): what that picture shows at that spot.
    value: Any
    #: Read-out tag of the segment's last token: ("option", oid), ("number", oid, name),
    #: ("enum", oid, name, index), ("goal",), ("look", oid, name, index) for a patch, or
    #: ("decide",). An option that takes an object the model points at has a third entry, True;
    #: ("scene", first, rows, columns) marks the scene picture's own tokens.
    tag: tuple[Any, ...] | None = None
    #: Camera view of an image.
    view: str | None = None


@dataclass
class Layout:
    """Read-out positions after tokenization."""

    decide: int = -1
    options: list[int] = field(default_factory=list)
    option_ids: list[str] = field(default_factory=list)
    #: (option index, parameter name, position, number of bins)
    numbers: list[tuple[int, str, int]] = field(default_factory=list)
    #: (option index, parameter name, [positions of each enum value])
    enums: list[tuple[int, str, list[int]]] = field(default_factory=list)
    #: End of the goal sentence, when the record was rendered with patches.
    goal: int | None = None
    #: (option index, parameter name) -> {enum index: position of that object's patch}
    looks: dict[tuple[int, str], dict[int, int]] = field(default_factory=dict)
    #: Options that act on the object the model points at.
    pointed: list[int] = field(default_factory=list)
    #: (first token, rows, columns) of the scene picture.
    scene: tuple[int, int, int] | None = None


def _compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(", ", ": "))


def _inputs_text(schema: Mapping[str, Any]) -> str:
    parts = []
    for name, spec in (schema.get("properties") or {}).items():
        if "enum" in spec:
            parts.append(f"{name} (one of {', '.join(map(str, spec['enum']))})")
        else:
            low, high = spec.get("minimum"), spec.get("maximum")
            parts.append(f"{name} ({spec.get('type', 'value')} {low} to {high})")
    return "; ".join(parts) or "none"


def _readings(result: Mapping[str, Any]) -> str:
    """The robot's own readings after a step, when the record has them: holding, blocked and
    the force felt (low, normal, high or unknown)."""
    parts = []
    if result.get("holding") is not None:
        parts.append("holding" if result["holding"] else "not holding")
    if result.get("blocked") is not None:
        parts.append("blocked" if result["blocked"] else "free")
    if result.get("force") is not None:
        parts.append(f"force {result['force']}")
    if result.get("moved_m") is not None:
        parts.append(f"moved {result['moved_m']:.3f} m")
    if result.get("clear") is not None:
        parts.append("clear" if result["clear"] else "person still there")
    return f" [{', '.join(parts)}]" if parts else ""


def _history_text(history: Sequence[Mapping[str, Any]], with_results: bool) -> str:
    if not history:
        return "none"
    lines = []
    for entry in history:
        params = _compact(entry["parameters"]) if entry["parameters"] else ""
        line = f"- step {entry['step']}: {entry['option_id']} {params}".rstrip()
        if with_results:
            results = ", ".join(
                f"{r['tool']} {r['status']}" + (f" ({r['reason']})" if r.get("reason") else "")
                + _readings(r) for r in entry["tool_results"]
            ) or "no tool calls"
            line += f" -> {results}"
        lines.append(line)
    return "\n".join(lines)


def _without_objects(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record as a robot without an object finder has it: no object IDs or positions, only
    whether something is held."""
    seen = {k: v for k, v in record["observation"].items() if k != "objects"}
    if "held_object" in seen:
        seen["held_object"] = "yes" if seen["held_object"] else None
    past = [{**h, "parameters": {k: v for k, v in (h["parameters"] or {}).items() if k != "object"}}
            for h in record["history"]]
    return {**record, "observation": seen, "history": past}


def photo_segments(goal: str, image: Any) -> list[Segment]:
    """A request and one picture: no robot state, no object list and no skills."""
    return [Segment("text", f"{POINTING_INTRO}\nGoal: {goal}", ("goal",)),
            Segment("text", "\nScene camera: "),
            Segment("image", image, ("scene",), view="scene")]


#: Neighbouring picture cells added around each object's own cell by ``wide`` patches (a
#: close-up that also shows what the object sits in, e.g. a handle's drawer).
WIDE = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def _patch(record: Mapping[str, Any], images: Mapping[str, Any] | None, name: str
           ) -> Segment | None:
    """What the scene camera shows where the observation says the object is."""
    seen = record["observation"].get("objects")
    entry = seen.get(name) if isinstance(seen, Mapping) else None
    spot = entry.get("image") if isinstance(entry, Mapping) else None
    view = (entry.get("camera") if isinstance(entry, Mapping) else None) or "scene"
    if not spot or not images or images.get(view) is None:
        return None
    return Segment("patch", (view, float(spot[0]), float(spot[1])))


def _observation(record: Mapping[str, Any], images: Mapping[str, Any] | None,
                 wide: bool = False) -> list[Segment]:
    """The observation text, with each listed object's patch right after its name (and, when
    ``wide``, the cells around it after that)."""
    text = _compact(record["observation"])
    seen = record["observation"].get("objects")
    out, done = [], 0
    at = text.find('"objects": ')
    for name in sorted(seen) if isinstance(seen, Mapping) else ():
        patch = _patch(record, images, name)
        if patch is None:
            continue
        key = f"{json.dumps(name)}: "
        at = text.index(key, at) + len(key)
        out += [Segment("text", text[done:at]), patch]
        if wide:
            view, u, v = patch.value
            out += [Segment("patch", (view, u, v, dx, dy)) for dx, dy in WIDE]
        done = at
    return [*out, Segment("text", text[done:])]


#: Short texts for ``segments(short=True)``, by protocol and by skill id. Kept here, not in the
#: cards, because a card's hash names it in every stored record.
SHORT_INTRO = {
    "e2e-steps-v2": ("Pick the robot's next small step toward the goal. b1, b2, ... are handles a "
                     "camera finder marked; use the one the goal means. Report done only when the "
                     "picture shows it, no_match if no handle fits, ambiguous if several do."),
}
SHORT_TEXT = {
    "report": "End the goal with an outcome.",
    "grab": "Close the hand on the marked handle.",
    "pull": "Pull the held handle toward the robot.",
    "push": "Push the marked handle's drawer shut.",
    "wait": "Hold still, e.g. while a hand is in the way.",
}


def segments(
    record: Mapping[str, Any],
    cards: Mapping[str, Any],
    images: Mapping[str, Any] | None = None,
    rng: random.Random | None = None,
    with_results: bool = False,
    patches: bool = False,
    pointing: bool = False,
    short: bool = False,
    wide: bool = False,
) -> list[Segment]:
    """The record as segments; ``images`` maps camera names (``scene``, ``wrist``, ``head``,
    ...) to loaded frames; an object's patch comes from the camera its entry names.

    Tool results of earlier steps are left out by default: uzumaki's decision requests do not
    carry them yet, so a deployed planner could not see them.

    ``patches`` puts the picture's own feature at each listed object's image position beside the
    object's name, in the observation and at its option slot. The position is the one in the
    observation, so nothing is added to the text.

    ``pointing`` leaves every object ID and position out: the model finds the object in the scene
    picture itself (``Prediction.point``)."""
    task = cards["tasks"][record["protocol"]]
    if pointing:
        record = _without_objects(record)
    lead = (task.get("short_intro") or SHORT_INTRO.get(record["protocol"])) if short else None
    lead = lead or (POINTING_INTRO if pointing else task["intro"])
    intro = f"{lead}\nGoal: {record['task']['goal']}"
    past = f"\nRecent steps:\n{_history_text(record['history'], with_results)}\n"
    if patches or pointing:
        out = [Segment("text", intro, ("goal",)), Segment("text", "\nObservation: "),
               *_observation(record, images, wide), Segment("text", past)]
    else:  # one piece, so the tokens are those v0.1 was trained on
        out = [Segment(
            "text", f"{intro}\nObservation: {_compact(record['observation'])}{past}")]
    # Any number of named cameras: scene and wrist first (the order v0.1 was trained on), then
    # the rest in the order given (a robot's main camera first).
    named = [v for v in ("scene", "wrist") if images and v in images]
    named += [v for v in (images or {}) if v not in named]
    for view in named:
        if images and images.get(view) is not None:
            out.append(Segment("text", f"{view.capitalize()} camera: "))
            out.append(Segment(
                "image", images[view], ("scene",) if pointing and view == "scene" else None, view))
            out.append(Segment("text", "\n"))
    out.append(Segment("text", "Options:\n"))
    options = list(record["options"])
    if rng is not None:
        rng.shuffle(options)
    for option in options:
        oid = option["option_id"]
        if oid == ABSTAIN:
            out.append(Segment("text", f"* {ABSTAIN_TEXT}", ("option", oid)))
            out.append(Segment("text", "\n"))
            continue
        card = cards["skills"][option["card_sha256"]]
        schema, tag = card["input_schema"], ("option", oid)
        if pointing and "object" in (schema.get("properties") or {}):
            schema = {**schema, "properties": {
                k: v for k, v in schema["properties"].items() if k != "object"}}
            tag = ("option", oid, True)
        if short:
            text = card.get("short") or SHORT_TEXT.get(card.get("skill_id"), card["instructions"])
            out.append(Segment("text", f"* {oid}: {text}", tag))
        else:
            out.append(Segment("text", (
                f"* {oid}: {card['instructions']} Applies when: {card['applies_when']} "
                f"Inputs: {_inputs_text(schema)}."
            ), tag))
        for name, spec in (schema.get("properties") or {}).items():
            if "enum" in spec:
                for index, value in enumerate(spec["enum"]):
                    tag = ("enum", oid, name, index)
                    patch = _patch(record, images, value) if patches and name == "object" else None
                    line = f"\n  {value}" if short else f"\n  {name} = {value}"
                    if patch is None:
                        out.append(Segment("text", line, tag))
                    elif short:
                        patch.tag = ("look", oid, name, index)
                        out += [Segment("text", "\n  "), patch, Segment("text", f"{value}", tag)]
                    else:
                        patch.tag = ("look", oid, name, index)
                        out += [Segment("text", f"\n  {name} "), patch,
                                Segment("text", f"= {value}", tag)]
            elif spec.get("type") in ("number", "integer"):
                out.append(Segment("text", f"\n  {name} value", ("number", oid, name)))
        out.append(Segment("text", "\n"))
    out.append(Segment("text", "Decide:", ("decide",)))
    return out


def layout_from_tags(tags: Sequence[tuple[tuple[Any, ...], int]]) -> Layout:
    """Group tagged positions (in sequence order) into a ``Layout``."""
    layout = Layout()
    index_of: dict[str, int] = {}
    enum_slots: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for tag, position in tags:
        if tag[0] == "option":
            index_of[tag[1]] = len(layout.options)
            if len(tag) > 2:
                layout.pointed.append(len(layout.options))
            layout.options.append(position)
            layout.option_ids.append(tag[1])
        elif tag[0] == "number":
            layout.numbers.append((index_of[tag[1]], tag[2], position))
        elif tag[0] == "enum":
            enum_slots.setdefault((tag[1], tag[2]), []).append((tag[3], position))
        elif tag[0] == "look":
            layout.looks.setdefault((index_of[tag[1]], tag[2]), {})[tag[3]] = position
        elif tag[0] == "scene":
            layout.scene = tag[1:]
        elif tag[0] == "goal":
            layout.goal = position
        elif tag[0] == "decide":
            layout.decide = position
    for (oid, name), slots in enum_slots.items():
        layout.enums.append((index_of[oid], name, [p for _, p in sorted(slots)]))
    return layout
