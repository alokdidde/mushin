"""Mushin as a step chooser for the Uzumaki end-to-end suite, over HTTP.

    python -m mushin.steps.serve CHECKPOINT [--port 8765] [--device cpu]

The suite's ``Http`` chooser posts ``/start`` with ``{"goal", "robot"}`` and ``/decide`` with
``{"view", "images": {"scene": "data:image/png;base64,..."}}``; the answer is
``{"step", "args", "p_success"}`` or ``{"report", "p_success"}``. The view becomes a record with
``mushin.steps.suite_data.decision_record``, the same function that made the training records.
The suite's camera finder marks the handles (``suite_data.marks``); Mushin picks a mark and the
server sends its place in the picture as the target.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from mushin.schema import ABSTAIN
from mushin.steps.suite_data import CARDS, MARKS, _uzumaki, card, decision_record, marks

POINTED = ("reach", "grab", "push")


def refine_point(scores: Any, grid: tuple[int, int]) -> tuple[float, float]:
    """Where Mushin points, finer than one token: the score-weighted centre of the best token
    and its neighbours. One token is 1/8 of the picture's height at 320 x 240, more than the
    suite's snap distance, so the bare token centre often misses the handle (on training scenes
    13% within the snap, against 58% with this)."""
    import torch

    rows, columns = grid
    scores = scores.detach().float().cpu().view(rows, columns)
    row, column = divmod(int(scores.argmax()), columns)
    top, bottom = max(0, row - 1), min(rows, row + 2)
    left, right = max(0, column - 1), min(columns, column + 2)
    weights = torch.softmax(scores[top:bottom, left:right].flatten(), 0).view(
        bottom - top, right - left)
    ys = (torch.arange(top, bottom, dtype=weights.dtype) + 0.5) / rows
    xs = (torch.arange(left, right, dtype=weights.dtype) + 0.5) / columns
    return float((weights.sum(0) * xs).sum()), float((weights.sum(1) * ys).sum())


def picture(data_url: str | None) -> Any:
    from PIL import Image

    if not data_url:
        return None
    raw = base64.b64decode(data_url.split(",", 1)[1] if "," in data_url else data_url)
    return Image.open(io.BytesIO(raw)).convert("RGB")


#: Inputs are padded at the end to a multiple of this many tokens. The GPU's linear-attention
#: kernels (flash-linear-attention, Triton) are tuned again for every new length, which took
#: seconds per decision and grew memory until the server was killed; a few fixed lengths
#: are tuned once. The model is causal, so padding at the end changes no earlier output.
BUCKET = 256


def padded(batch: dict[str, Any], pad_id: int, bucket: int = BUCKET) -> dict[str, Any]:
    import torch

    width = batch["input_ids"].shape[1]
    extra = -width % bucket
    if not extra:
        return batch
    rows = batch["input_ids"].shape[0]
    out = dict(batch)
    out["input_ids"] = torch.cat([batch["input_ids"],
                                  torch.full((rows, extra), pad_id, dtype=torch.long)], 1)
    for key in ("attention_mask", "image_mask"):
        out[key] = torch.cat([batch[key], torch.zeros((rows, extra), dtype=batch[key].dtype)], 1)
    return out


class Chooser:
    """One loaded checkpoint; ``decide`` maps a suite view (and its picture) to an answer."""

    def __init__(self, checkpoint: str, device: str = "cpu") -> None:
        import torch

        from mushin.train import checkpoint as saved

        self.device = device
        #: One decision at a time: the Qwen backbone keeps per-call state (rope offsets), so
        #: concurrent requests corrupt each other (index out of bounds on the GPU),
        #: and every request runs on this one thread: the HTTP server starts a thread per
        #: request, and each new thread that touches the GPU got its own GPU state, so each
        #: decision was slower than the last and memory grew until the server was killed.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chooser")
        _uzumaki()  # the camera finder
        self.model = saved.load_for_inference(checkpoint, device).eval()
        config = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
        self.with_results = bool(config["data"].get("with_results", False))
        #: Marks carry their length (data v3 on); older checkpoints never saw it.
        self.with_sizes = bool(config["data"].get("mark_sizes", False))

    def decide(self, view: dict[str, Any], images: dict[str, Any]) -> dict[str, Any]:
        return self.worker.submit(self._timed, view, images).result()

    def _timed(self, view: dict[str, Any], images: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        answer = self._decide_table(view, images) if "cameras" in view \
            else self._decide(view, images)
        answer["model_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return answer

    def _decide_table(self, view: dict[str, Any], images: dict[str, Any]) -> dict[str, Any]:
        """A tabletop view (``mushin.table.loop.build_view``): marks come merged from every
        camera in the view, one picture per camera."""
        import torch

        from mushin.model.sequence import layout_from_tags, segments
        from mushin.table import data as table
        from mushin.train.sft import autocast

        record = table.decision_record(view)
        marks = set(view["marks"])
        self.last_marks = len(marks)
        self.last_finder = f"{len(images)} cameras"
        backbone = self.model.backbone
        encoded = backbone.encode(segments(record, table.CARDS, images, None, self.with_results,
                                           backbone.object_patches, backbone.pointing,
                                           getattr(backbone, "short_text", False),
        wide=getattr(backbone, "wide_patches", False)))
        layout = layout_from_tags(encoded.tags)
        with torch.inference_mode(), autocast(self.device):
            prediction = self.model(padded(backbone.collate([encoded]), backbone.pad_token_id),
                                    [layout])[0]
        probs = torch.softmax(prediction.choice.float(), -1)
        ids = list(layout.option_ids)
        for k, oid in enumerate(ids):
            name = oid.split("@")[0]
            if oid == ABSTAIN or (not marks and name in ("pick", "place", "slide", "press")):
                probs[k] = -1.0
        best = int(probs.argmax())
        name = ids[best].split("@")[0]
        schema = table.card(name)["input_schema"]["properties"]
        args: dict[str, Any] = {}
        for at, field, logits in prediction.enums:
            if at == best and field in schema and "enum" in schema[field]:
                values = schema[field]["enum"]
                scores = logits.float().cpu().clone()
                if field in ("object", "to"):  # only marks the finder gave
                    for k, value in enumerate(values):
                        if value not in marks:
                            scores[k] = -float("inf")
                args[field] = values[int(scores.argmax())]
        p_success = round(float(torch.sigmoid(prediction.success.float())[best]), 4)
        if name == "report":
            return {"report": args.get("outcome", "stuck"), "p_success": p_success}
        if name == "wait":
            args["seconds"] = 2.0
        return {"step": name, "args": args, "p_success": p_success}

    def _decide(self, view: dict[str, Any], images: dict[str, Any]) -> dict[str, Any]:
        import numpy as np
        import torch

        from mushin.model.sequence import layout_from_tags, segments
        from mushin.train.sft import autocast
        from mushin.uzumaki_adapter.planner import number_value

        scene = images.get("scene")
        sizes: dict[str, int] = {}
        depths: dict[str, float] = {}
        array = np.asarray(scene) if scene is not None else None
        tick = time.perf_counter()
        if view.get("marks") is not None:  # a detector's marks came with the view
            bars = sorted(view["marks"], key=lambda b: (round(b["v"], 2), b["u"]))[:len(MARKS)]
            found = {m: (b["u"], b["v"]) for m, b in zip(MARKS, bars, strict=False)}
            sizes.update({m: b["length_px"] for m, b in zip(MARKS, bars, strict=False)})
            depths = {m: b["out_m"] for m, b in zip(MARKS, bars, strict=False) if "out_m" in b}
        else:
            found = marks(array, sizes) if array is not None else {}
        self.last_marks = len(found)
        self.last_finder = (f"{array.shape[1]}x{array.shape[0]} mean {array.mean():.0f} "
                            f"finder {(time.perf_counter() - tick) * 1000:.0f} ms"
                            if array is not None else "no picture")
        save = os.environ.get("MUSHIN_SAVE_VIEWS")
        if save and array is not None and getattr(self, "saved", 0) < 40:
            self.saved = getattr(self, "saved", 0) + 1
            os.makedirs(save, exist_ok=True)
            images["scene"].save(os.path.join(save, f"view-{self.saved:02d}.png"))
        record = decision_record(view, found, sizes=sizes if self.with_sizes else None,
                                 depths=depths or None)
        dump = os.environ.get("MUSHIN_DUMP_RECORDS")
        if dump:
            with open(dump, "a") as fh:
                fh.write(json.dumps({"record": record, "images": sorted(images)}) + "\n")
        backbone = self.model.backbone
        encoded = backbone.encode(segments(record, CARDS, images, None, self.with_results,
                                           backbone.object_patches, backbone.pointing,
        getattr(backbone, "short_text", False),
        wide=getattr(backbone, "wide_patches", False)))
        layout = layout_from_tags(encoded.tags)
        with torch.inference_mode(), autocast(self.device):
            prediction = self.model(padded(backbone.collate([encoded]), backbone.pad_token_id),
                                    [layout])[0]
        probs = torch.softmax(prediction.choice.float(), -1)
        ids = list(layout.option_ids)
        if ABSTAIN in ids:  # the suite has no "abstain": the best of the rest
            probs[ids.index(ABSTAIN)] = -1.0
        hand_at = record["observation"].get("hand_at")
        regrab = (not found and hand_at is not None
                  and os.environ.get("MUSHIN_REGRAB", "1") != "0")
        if not found and prediction.point is None and not regrab:
            # Nothing to aim at (the finder saw no handle, e.g. a hand covers it): take the best
            # step that needs no mark (wait, let go, report) instead of giving up at once.
            for k, oid in enumerate(ids):
                if oid.split("@")[0] in POINTED:
                    probs[k] = -1.0
        best = int(probs.argmax())
        name = ids[best].split("@")[0]
        success = torch.sigmoid(prediction.success.float())
        p_success = round(float(success[best]), 4)
        schema = card(name)["input_schema"]["properties"]
        args: dict[str, Any] = {}
        for at, field, logits in prediction.numbers:
            if at == best:
                args[field] = round(number_value(logits, schema[field]), 4)
        for at, field, logits in prediction.enums:
            if at == best and field in schema and "enum" in schema[field]:
                values = schema[field]["enum"]
                scores = logits.float().cpu().clone()
                if field == "object":  # only marks the finder gave
                    for k, value in enumerate(values):
                        if value not in found:
                            scores[k] = -float("inf")
                    if not found:
                        continue
                args[field] = values[int(scores.argmax())]
        if name == "report":
            return {"report": args.get("outcome", "stuck"), "p_success": p_success}
        mark = args.pop("object", None)
        if name in POINTED and mark in found:
            args["point_u"], args["point_v"] = (round(x, 4) for x in found[mark])
        elif name in POINTED and prediction.point is not None:
            u, v = refine_point(prediction.point[:-1].float(), prediction.grid)
            args["point_u"], args["point_v"] = round(u, 4), round(v, 4)
        if name in POINTED and "point_u" not in args and regrab:
            # No mark, but the hand was just on the handle (it slipped off, or its own arm now
            # hides it): aim where the hand was, as the robot itself knows. Training labels
            # re-grab here (the teacher aims at the handle the finder missed).
            args["point_u"], args["point_v"] = (round(float(x), 4) for x in hand_at)
        if name in POINTED and "point_u" not in args:  # nothing marked: say so honestly
            return {"report": "no_match", "p_success": 0.0}
        if name == "wait":
            args.setdefault("seconds", 2.0)
        return {"step": name, "args": args, "p_success": p_success}


def memory() -> str:
    """Server memory, logged with each decision so growth shows in the log."""
    import resource

    import torch

    text = f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB"
    if torch.cuda.is_available():
        text += f" gpu {torch.cuda.memory_allocated() // 2**20} MB"
    return text


def handler_for(chooser: Chooser) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body: dict[str, Any], status: int = 200) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path.rstrip("/") == "/start":
                    self._reply({"ok": True})
                elif self.path.rstrip("/") == "/decide":
                    started = time.perf_counter()
                    sent = body.get("images") or {}
                    if "cameras" in body["view"]:  # tabletop: every camera's picture, by name
                        images = {name: picture(url) for name, url in sent.items()}
                    else:
                        images = {"scene": picture(sent.get("scene"))}
                    answer = chooser.decide(body["view"], images)
                    answer["ms"] = round((time.perf_counter() - started) * 1000, 1)
                    line = f"decide {answer['ms']:.0f} ms model {answer['model_ms']:.0f} ms"
                    line += (f" marks {getattr(chooser, 'last_marks', '?')}"
                             f" [{getattr(chooser, 'last_finder', '')}]"
                             f" -> {answer.get('step') or 'report ' + str(answer.get('report'))}")
                    print(f"{line} {memory()}", file=sys.stderr, flush=True)
                    self._reply(answer)
                else:
                    self._reply({"error": "unknown path"}, 404)
            except Exception as error:  # noqa: BLE001 - answer, never hang the suite
                traceback.print_exc()
                self._reply({"error": f"{type(error).__name__}: {error}"[:300]}, 500)

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mushin.steps.serve", description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2,
                        help="CPU threads for torch: the suite's simulator workers share the CPU")
    o = parser.parse_args(argv)
    import torch

    torch.set_num_threads(o.threads)
    chooser = Chooser(o.checkpoint, o.device)
    warm = {"goal": "Open the drawer.", "decision": 1, "left": 14, "history": [],
            "robot": {"body": "panda", "holding": False, "hand_at": None},
            "steps": ["reach", "grab", "pull", "push", "let-go", "wait"]}
    from PIL import Image

    for _ in range(3):  # first calls build GPU kernels; report how long a decision takes
        started = time.perf_counter()
        chooser.decide(warm, {"scene": Image.new("RGB", (320, 240), (90, 90, 90))})
        print(f"warm-up decision {(time.perf_counter() - started) * 1000:.0f} ms", flush=True)
    server = ThreadingHTTPServer((o.host, o.port), handler_for(chooser))
    print(f"mushin step chooser on http://{o.host}:{o.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
