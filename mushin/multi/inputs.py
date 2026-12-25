"""Read back exactly what the model receives, and stop if an answer is in it or a picture isn't.

    python -m mushin.multi.inputs DIR [--config FILE] [--sample 400] [--show DIR]

Encodes records with the training code and the real tokenizer and image processor (no weights),
then works only from the encoded tokens and pixels:

- the text holds nothing but the known parts, and says no colour, shape or size outside the request
  and the fixed skill and task cards;
- twins have the same text, token for token, at their first decision;
- twins' pictures differ only around the objects, so nothing else in them gives the answer away
  (uzumaki's target mark once did: it was drawn at the size of the right object);
- every picture that should be there is, isn't blank, and is this record's own, not its twin's.

Exits non-zero on any failure, so a training job can run it first. ``--show`` writes the decoded
text and pictures of two pairs.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from mushin.model.sequence import POINTING_INTRO
from mushin.multi import pairs
from mushin.multi.scene import TEST_FAMILY

#: Everything an observation may hold; an object is only an ID with a position.
OBSERVATION = {"gripper_state", "held_object", "objects", "observation_id", "target_pose"}
OBJECT = {"image", "x_m", "y_m"}
POSE = {"x_m", "y_m", "yaw_deg"}
HISTORY = re.compile(r"none|(- step \d+: [\w@.-]+( \{[^{}]*\})?( -> [\w (),-]+)?\n?)+")
HISTORY_PARAMETERS = {"object", "approach", "grasp_height_m", "duration_ms"}
LOOKS = re.compile(
    r"\b(black|white|gr[ae]y|red|green|blue|yellow|orange|purple|pink|brown|cyan|cube|box|block"
    r"|cylinder|mug|cup|can|bottle|tall|short|small\w*|large\w*|big\w*|wide\w*|heavy|light"
    r"|slippery)\b", re.I)
#: Mean difference (of 255) above which a decoded picture isn't the file it should be.
SAME_PICTURE = 4.0
BLANK_STD = 3.0
#: Twins may differ this near an object (fraction of the width: it, its shadow, its reflection);
#: elsewhere, at most this many pixels by more than the noise.
NEAR_OBJECT, STRAY_PIXELS, NOISE = 0.14, 20, 30
#: Long shadows and reflections on the robot reach further in about 2% of pairs; the target mark
#: that gave answers away did in 16%.
STRAY_SHARE = 0.05


def model_reader(name: str, image_side: int | None = None, patches: bool = False,
                 pointing: bool = False) -> Any:
    """The model's own encoder without its weights."""
    from transformers import AutoConfig, AutoProcessor

    from mushin.model.backbone import VisionLanguageBackbone

    processor, config = AutoProcessor.from_pretrained(name), AutoConfig.from_pretrained(name)
    reader = VisionLanguageBackbone.__new__(VisionLanguageBackbone)
    object.__setattr__(reader, "__dict__", {
        "tokenizer": processor.tokenizer, "image_processor": processor.image_processor,
        "image_token_id": config.image_token_id, "vision_start": config.vision_start_token_id,
        "vision_end": config.vision_end_token_id, "merge": config.vision_config.spatial_merge_size,
        "image_side": image_side, "object_patches": patches,
        "pointing": pointing,
        "pad_token_id": processor.tokenizer.pad_token_id,
    })
    return reader


def text_of(reader: Any, encoded: Any) -> str:
    """The tokens as text, each picture as ``<picture>`` and each object's patch as ``<patch>``."""
    slots = sorted(slot for slot, _ in encoded.patches)
    parts = []
    for start, end in zip([0, *(s + 1 for s in slots)], [*slots, len(encoded.input_ids)],
                          strict=True):
        keep = [i for i, m in zip(encoded.input_ids[start:end], encoded.image_mask[start:end],
                                  strict=True) if not m]
        parts.append(reader.tokenizer.decode(keep, clean_up_tokenization_spaces=False))
    text = "<patch>".join(parts)
    pair = reader.tokenizer.decode([reader.vision_start, reader.vision_end])
    return text.replace(pair, "<picture>")


def picture_of(reader: Any, payload: Any) -> np.ndarray:
    """The pixels behind one image payload, as uint8 RGB (undoes patches and normalisation)."""
    pixels, grid = payload
    p, m, processor = reader.image_processor, reader.merge, reader.image_processor
    size, (_, h, w) = p.patch_size, (int(g) for g in grid)
    patches = pixels.float().numpy().reshape(
        h // m, w // m, m, m, 3, p.temporal_patch_size, size, size)[:, :, :, :, :, 0]
    image = patches.transpose(0, 2, 5, 1, 3, 6, 4).reshape(h * size, w * size, 3)
    image = image * np.array(processor.image_std) + np.array(processor.image_mean)
    return (image * 255).round().clip(0, 255).astype(np.uint8)


def text_faults(text: str, record: dict[str, Any], cards: dict[str, Any],
                pointing: bool = False) -> list[str]:
    """What the text should not hold. A pointing model may see no object ID or position either."""
    task = cards["tasks"][record["protocol"]]
    head, _, options = text.partition("Options:\n")
    intro = POINTING_INTRO if pointing else task["intro"]
    match = re.fullmatch(
        re.escape(f"{intro}\nGoal: {record['task']['goal']}\n")
        + r"Observation: (?P<seen>.*)\nRecent steps:\n(?P<past>(?:.|\n)*?)\n"
        r"(?:Scene camera: <picture>\n)?(?:Wrist camera: <picture>\n)?", head)
    if match is None:
        return ["the text has a part it should not have"]
    found = []
    seen = json.loads(match["seen"])
    extra = set(seen) - (OBSERVATION - {"objects"} if pointing else OBSERVATION)
    extra |= {k for o in seen.get("objects", {}).values() for k in set(o) - OBJECT}
    extra |= set(seen["target_pose"]) - POSE
    if extra:
        found.append(f"unexpected observation fields {sorted(extra)}")
    if pointing and (seen.get("held_object") not in (None, "yes")
                     or re.search(r"\b[A-F]\b", match["seen"] + match["past"] + options)):
        found.append("an object's ID is in the text")
    if not HISTORY.fullmatch(match["past"]):
        found.append(f"unexpected history: {match['past'][:80]!r}")
    for given in re.findall(r"\{[^{}]*\}", match["past"]):
        if set(json.loads(given)) - HISTORY_PARAMETERS:
            found.append(f"unexpected history parameters {given}")
    # A skill's own name ("place-box") is the same in every scene.
    for part in (match["seen"], re.sub(r"(- step \d+: )[\w-]+@", r"\1", match["past"])):
        if LOOKS.search(part):
            found.append(f"an object's look is in the text: {LOOKS.search(part)[0]!r}")
    # The options are fixed cards: the same text whichever scene it is.
    allowed = {cards["skills"][o["card_sha256"]]["instructions"] for o in record["options"]
               if o["kind"] == "skill"}
    for line in options.splitlines():
        if not (line.startswith("  ") or line.startswith("* abstain") or line == "Decide:"
                or any(a in line for a in allowed)):
            found.append(f"unexpected option text {line[:80]!r}")
    return found


def stray_pixels(a: np.ndarray, b: np.ndarray, records: tuple[dict[str, Any], ...]) -> int:
    """How many pixels differ between twins' scene pictures away from every listed object."""
    height, width = a.shape[:2]
    y, x = np.mgrid[:height, :width]
    differs = np.abs(a.astype(np.int16) - b).max(2) > NOISE
    for record in records:
        for u, v in record["faults"]["truth"]["uv"].values():
            differs &= np.hypot(x - u * width, y - v * height) >= NEAR_OBJECT * width
    return round(int(differs.sum()) * (384 / width) ** 2)  # as in the 384 px frames as stored


def picture_faults(shown: dict[str, np.ndarray], record: dict[str, Any], data: Path,
                   other: dict[str, Any] | None) -> list[str]:
    from PIL import Image

    def far(view: str, source: dict[str, Any]) -> float:
        image = shown[view]
        with Image.open(data / source["frames"][view]) as file:
            wanted = file.convert("RGB").resize(image.shape[1::-1], Image.Resampling.BICUBIC)
        return float(np.abs(np.asarray(wanted, np.int16) - image).mean())

    found = []
    for view, image in shown.items():
        # A lens fault can leave a dark picture; it must then be dark in the file too.
        if image.std() < BLANK_STD and not record["faults"]["scene"]["disturbance"]["name"]:
            found.append(f"the {view} picture is blank")
        if far(view, record) > SAME_PICTURE:
            found.append(f"the {view} picture isn't this record's")
    both = [v for v in shown if other and other["frames"].get(v)]
    if both and sum(far(v, record) for v in both) >= sum(far(v, other) for v in both):
        found.append("the pictures are as close to the twin's as to their own")
    return found


def patch_faults(reader: Any, encoded: Any, text: str, record: dict[str, Any]) -> list[str]:
    """Each object's patch must repeat the scene picture's token at that object's own position."""
    if not reader.object_patches or not record["frames"].get("scene"):
        return ["a patch without a scene picture"] if encoded.patches else []
    seen = record["observation"]["objects"]
    head, _, options = text.partition("Options:\n")
    named = re.findall(r'"([^"]+)": <patch>\{', head)
    named += re.findall(r"\n  object <patch>= (\S+)", options)
    located = [name for name, o in seen.items() if o.get("image")]
    if len(named) != len(encoded.patches) or set(named) != set(located):
        return ["an object's patch is missing or misplaced"]
    first = encoded.image_mask.index(1)
    rows, columns = reader.grid(encoded.images[0])
    for name, (_, source) in zip(named, encoded.patches, strict=True):
        u, v = seen[name]["image"]
        row, column = divmod(source - first, columns)
        if abs((column + 0.5) / columns - u) > 1 / columns or \
                abs((row + 0.5) / rows - v) > 1 / rows:
            return ["a patch shows another place than its object's"]
    return []


def check(data: Path, reader: Any, sample: int, results: bool, seed: int = 0,
          show: Path | None = None) -> dict[str, Any]:
    from mushin.data.splits import read_records
    from mushin.train.data import make_example

    cards = json.loads((data / "cards.json").read_text())
    records = list(read_records(data / "records.jsonl"))
    scorable = pairs.scorable(records)
    rng = random.Random(seed)
    twins = rng.sample(scorable, min(sample // 4, len(scorable)))
    later = [r for r in records if r["step"]]
    rows = [(a, b) for pair in twins for a, b in (pair, pair[::-1])]
    rows += [(r, None) for r in rng.sample(later, min(sample // 2, len(later)))]
    faults: Counter[str] = Counter()
    texts: dict[str, str] = {}
    scenes: dict[str, np.ndarray] = {}
    pictures = missing = compared = stray = 0
    for record, other in rows:
        example = make_example(record, cards, reader, data, None, True, results)
        text = text_of(reader, example.encoded)
        plain = text.replace(" <patch>=", " =").replace("<patch>", "")
        views = [v for v in ("scene", "wrist") if record["frames"].get(v)]
        shown = {v: picture_of(reader, payload)
                 for v, payload in zip(views, example.encoded.images, strict=True)}
        pictures, missing = pictures + len(shown), missing + 2 - len(shown)
        found = text_faults(plain, record, cards, reader.pointing)
        found += picture_faults(shown, record, data, other)
        if len(shown) != text.count("<picture>"):
            found.append("pictures and their places in the text don't match")
        found += patch_faults(reader, example.encoded, text, record)
        if other is not None:
            mate = texts.setdefault(record["seed"], text)
            if mate != text:
                found.append("twins differ in their text")
            if "scene" in shown:
                seen = scenes.pop(record["seed"], None)
                if seen is None:
                    scenes[record["seed"]] = shown["scene"]
                else:
                    compared += 1
                    stray += stray_pixels(seen, shown["scene"], (record, other)) > STRAY_PIXELS
        faults.update(found)
        if show is not None and other is not None and len(texts) <= 2:
            from PIL import Image

            show.mkdir(parents=True, exist_ok=True)
            name = f"pair{len(texts)}-{record['faults']['scene']['twin']}"
            (show / f"{name}.txt").write_text(
                f"{text}\n\n--- not shown to the model ---\nright answer: "
                f"{pairs.right_answer(record)}\n")
            for view, image in shown.items():
                Image.fromarray(image).save(show / f"{name}-{view}.png")
    if stray > STRAY_SHARE * compared:
        faults["twins' pictures differ away from the objects"] = stray
    return {"checked": len(rows), "pairs_compared": compared, "pairs_with_stray_pixels": stray,
            "first_decisions": 2 * len(twins), "pictures": pictures,
            "missing_pictures": missing, "faults": dict(faults),
            "test_looks": sum(f"-{TEST_FAMILY}-" in r["seed"] for r, _ in rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.multi.inputs", description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/multi_pilot.yaml"))
    parser.add_argument("--sample", type=int, default=400)
    parser.add_argument("--show", type=Path)
    options = parser.parse_args(argv)
    from mushin.train.sft import load_config

    config = load_config(options.config)
    report = check(options.data, model_reader(
        config["backbone"]["name"], config["backbone"].get("image_side"),
        config["backbone"].get("object_patches", False),
        config["backbone"].get("pointing", False)), options.sample,
                   config["data"].get("with_results", False), show=options.show)
    print(json.dumps(report, indent=1))
    return int(bool(report["faults"]))


if __name__ == "__main__":
    raise SystemExit(main())
