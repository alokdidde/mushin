"""Typed decision heads read at the tagged positions of one shared-state pass.

- choice: dot product between the projected decision token and each option's last token
  (abstain included), divided by a fitted temperature;
- yes/no: P(success) per skill option from its last token;
- value bins: a distribution over ``NUMBER_BINS`` for each number parameter slot;
- enums: dot product between a parameter query and each value's slot;
- match (only with ``object_patches``): the request against what the camera shows at each object,
  added to that object's enum logit. How well the best object fits is added to the option's
  choice logit, so a request nothing fits leaves abstaining ahead;
- point (only with ``pointing``): the same match against every token of the scene picture.

The scores do not depend on the order options are listed in except through the backbone's
context, and options are shuffled in training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from mushin.data.labels import NUMBER_BINS
from mushin.model.backbone import Backbone, scaled_dot
from mushin.model.sequence import Layout


@dataclass
class Prediction:
    option_ids: list[str]
    choice: torch.Tensor  # [n_options] logits
    success: torch.Tensor  # [n_options] logits (the abstain entry is unused)
    numbers: list[tuple[int, str, torch.Tensor]]  # (option index, name, [bins] logits)
    enums: list[tuple[int, str, torch.Tensor]]  # (option index, name, [values] logits)
    #: Pointing: [scene tokens + 1] logits, row by row, the last one for "nothing fits".
    point: torch.Tensor | None = None
    grid: tuple[int, int] | None = None  # rows and columns of the scene tokens


#: Inputs of the fit count: logsumexp, soft count, best and second-best margin, "no marks".
FIT_FEATURES = 5
#: Most values an "outcome" parameter has (done, no_match, ambiguous, unreachable, stuck).
OUTCOME_SLOTS = 8


class ObjectMatch(nn.Module):
    """Scores each object's picture feature against the request. The language model alone did not
    learn this link in the 2,500-decision pilots; a bilinear score learns it from 700 pairs.

    With ``compare`` (v5), each marked object is also read where it sits in the text (its size,
    for one) and the marks look at each other and at the request before they are scored, so
    "the smaller yellow handle" is decided between the handles, not for each one alone."""

    def __init__(self, hidden_size: int, width: int, compare: bool = False) -> None:
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width),
                                   nn.GELU(), nn.Linear(width, width))
        self.look = nn.LayerNorm(hidden_size)
        # Each look, and how it differs from the others here ("the largest object").
        self.key = nn.Linear(2 * hidden_size, width)
        self.none = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 1))
        self.compare = None
        if compare:
            self.text = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
            self.goal_token = nn.Linear(width, width)
            self.compare = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0,
                                                      batch_first=True, norm_first=True)
            # Starts as "no change", so the plain match is where training begins.
            self.out = nn.Linear(width, width)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, goal: torch.Tensor, looks: torch.Tensor,
                texts: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """[looks] scores, and the score of "nothing fits"."""
        looks = self.look(looks.float())
        keys = self.key(torch.cat([looks, looks - looks.mean(0)], -1))
        query = self.query(goal.float())
        if self.compare is not None and texts is not None:
            marks = keys + self.text(texts.float())
            sequence = torch.cat([self.goal_token(query)[None], marks])[None]
            keys = keys + self.out(self.compare(sequence)[0, 1:])
        return scaled_dot(query, keys), self.none(goal.float()).squeeze(-1)


class DecisionHead(nn.Module):
    def __init__(self, hidden_size: int, width: int = 256, match: bool = False,
                 compare: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.decide = nn.Linear(hidden_size, width)
        self.option = nn.Linear(hidden_size, width)
        self.success = nn.Sequential(nn.Linear(hidden_size, width), nn.GELU(), nn.Linear(width, 1))
        self.number = nn.Sequential(nn.Linear(hidden_size, width), nn.GELU(),
                                    nn.Linear(width, NUMBER_BINS))
        self.enum_query = nn.Linear(hidden_size, width)
        self.enum_key = nn.Linear(hidden_size, width)
        self.match = ObjectMatch(hidden_size, width, compare) if match else None
        # How many marked objects fit the request, and how well, for an "outcome" parameter:
        # "nothing fits" and "two fit" look alike to the enum query, which never sees the match
        # scores. Zero at first, so older checkpoints load and answer as before.
        self.fit_count = nn.Linear(FIT_FEATURES, OUTCOME_SLOTS) if match else None
        if self.fit_count is not None:
            nn.init.zeros_(self.fit_count.weight)
            nn.init.zeros_(self.fit_count.bias)
        # Fitted on the calibration split (mushin.train.calibrate); 1.0 until then.
        self.register_buffer("choice_temperature", torch.ones(()))
        self.register_buffer("success_temperature", torch.ones(()))

    def forward(self, hidden: torch.Tensor, layout: Layout,
                looks: dict[int, torch.Tensor] | None = None,
                scene: torch.Tensor | None = None) -> Prediction:
        """``looks`` maps a patch slot's position to its picture feature; ``scene`` holds the
        scene picture's features."""
        point = None
        if self.match is not None and scene is not None and layout.scene is not None:
            scores, none = self.match(hidden[layout.goal], scene)
            point = torch.cat([scores, none[None]])
        if not layout.options:  # a photo with a request and nothing to choose from
            empty = hidden.new_zeros(0, dtype=torch.float32)
            return Prediction([], empty, empty, [], [], point, layout.scene and layout.scene[1:])
        h = self.norm(hidden.float())
        options = h[layout.options]
        choice = scaled_dot(self.decide(h[layout.decide]), self.option(options))
        success = self.success(options).squeeze(-1)
        numbers = [(o, name, self.number(h[p])) for o, name, p in layout.numbers]
        enums = [
            (o, name, scaled_dot(self.enum_query(h[layout.options[o]]), self.enum_key(h[ps])))
            for o, name, ps in layout.enums
        ]
        if self.fit_count is not None and layout.goal is not None:
            enums = self._outcome_from_fits(hidden, layout, looks or {}, enums)
        if self.match is not None and looks and layout.goal is not None:
            fits = torch.zeros_like(choice)
            for n, (o, name, logits) in enumerate(enums):
                slots = layout.looks.get((o, name))
                if not slots:
                    continue
                scores, none = self.match(hidden[layout.goal],
                                         torch.stack([looks[p] for p in slots.values()]),
                                         hidden[list(slots.values())])
                at = torch.tensor(list(slots), device=logits.device)
                enums[n] = (o, name, logits.index_add(0, at, scores.to(logits.dtype)))
                fit = scores.logsumexp(0) - none
                fits = fits.index_add(0, torch.tensor([o], device=fits.device),
                                      fit[None].to(fits.dtype))
            choice = choice + fits
        if point is not None and layout.pointed:
            fits = torch.zeros_like(choice)
            fits[layout.pointed] = (point[:-1].logsumexp(0) - point[-1]).to(fits.dtype)
            choice = choice + fits
        return Prediction(layout.option_ids, choice / self.choice_temperature,
                          success / self.success_temperature, numbers, enums,
                          point, layout.scene and layout.scene[1:])


    def _outcome_from_fits(self, hidden: torch.Tensor, layout: Layout,
                           looks: dict[int, torch.Tensor],
                           enums: list[tuple[int, str, torch.Tensor]]
                           ) -> list[tuple[int, str, torch.Tensor]]:
        if not any(name == "outcome" for _, name, _ in enums):
            return enums
        slots = next((s for s in layout.looks.values() if s), None)
        if slots and all(p in looks for p in slots.values()):
            scores, none = self.match(hidden[layout.goal],
                                      torch.stack([looks[p] for p in slots.values()]),
                                      hidden[list(slots.values())])
            margin = scores - none
            top = margin.topk(min(2, margin.numel())).values
            second = top[1] if top.numel() > 1 else margin.new_tensor(-10.0)
            features = torch.stack([margin.logsumexp(0), torch.sigmoid(margin).sum(),
                                    top[0], second, margin.new_tensor(0.0)])
        else:  # no marks at all
            features = hidden.new_tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
        bias = self.fit_count(features.float())
        return [(o, name, logits + bias[: logits.numel()].to(logits.dtype))
                if name == "outcome" else (o, name, logits) for o, name, logits in enums]


class MushinModel(nn.Module):
    def __init__(self, backbone: Backbone, head_width: int = 256, compare: bool = False) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = DecisionHead(backbone.hidden_size, head_width,
                                 match=backbone.object_patches or backbone.pointing,
                                 compare=compare)

    def forward(self, batch: dict[str, Any], layouts: list[Layout]) -> list[Prediction]:
        hidden = self.backbone(batch)
        looks: list[dict[int, torch.Tensor]] = [{} for _ in layouts]
        for (row, slot, _), look in zip(batch["patches"], batch.get("looks", ()), strict=False):
            looks[row][slot] = look
        scenes = batch.get("scene_looks") or [None] * len(layouts)
        return [self.head(hidden[row], layout, looks[row], scenes[row])
                for row, layout in enumerate(layouts)]

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Only what training changes (head, LoRA, connector), for small checkpoints."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        names |= {n for n, _ in self.named_buffers() if n.startswith("head.")}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}
