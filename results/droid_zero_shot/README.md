# Mushin v0.1 zero-shot on real DROID footage (2026-12-25)

**Result: chance.** Mushin v0.1's success prediction does not tell DROID's successful attempts from its failed ones, at the start, middle or end of an attempt. The cause is the one found in the sim: v0.1 barely reads its camera frames.

## Setup
- Model: `alokdidde/mushin-0.8b-v0.1`, no training, CPU float32.
- Data: `lerobot/droid_1.0.1` (DROID, CC BY 4.0). 409 episodes from 3 recording batches (210 successes, 199 failures, each at least 3 s long).
- Each episode became a `pick-place-v1` decision at its first, middle and last frame. Exterior camera as the scene view, wrist camera as the wrist view, centre-cropped to 224 px. Gripper state from DROID (open or holding); fixed in-reach target; no history.

## Mushin's scores (AUROC, 0.5 = chance)
| frame | P(success) pick-and-place | best skill | not abstain | same, within gripper state |
|---|---|---|---|---|
| start | 0.52 (0.46-0.57) | 0.51 | 0.50 | 0.51 |
| middle | 0.60 (0.54-0.66) | 0.61 | 0.60 | 0.50 |
| end | 0.38 (0.33-0.44) | 0.37 | 0.38 | 0.49 |

The middle and end numbers come only from the gripper text: once episodes are compared within the same gripper state, every score is 0.45-0.51. On start frames (gripper open in all but one) P(success) varies by a standard deviation of 0.006 across 409 different real scenes.

## Shortcut baselines on the same episodes
| baseline | AUROC |
|---|---|
| episode length | 0.58 |
| lab building + operator (5-fold CV) | **0.73** |
| gripper position at that frame (CV) | 0.50 / 0.60 / 0.62 (start/middle/end) |

DROID's success rate differs a lot by lab and operator. Any model trained on DROID outcomes must be split and scored by lab, or it will learn who recorded the attempt.

## Does v0.1 use its frames? (sim check, 60 M0 records)
| frames given | mean change in P(success) | mean change in P(choice) | success AUROC |
|---|---|---|---|
| own frames | | | 0.88 |
| another episode's frames | 0.0009 | 0.0017 | 0.88 |
| no frames | 0.0049 | 0.0066 | 0.88 |

This agrees with the separate report that v0.1 does not use its camera frames.

## Is success visible in the frames at all? (linear probes, folds grouped by lab building)
| frame | 16 px colour thumbnails | Mushin's vision features (frozen tower + connector, mean-pooled) |
|---|---|---|
| start | 0.65 | 0.54 |
| middle | 0.64 | 0.57 |
| end | 0.67 | 0.63 |

The signal in single frames is weak. Thumbnails beating the vision features likely means thumbnails pick up scene and lab look that grouping by the (noisy) building field doesn't fully remove. Mushin's pooled features carry a little outcome information at the end frame (0.63), so the vision tower is not blind, but this probe cannot show how much a trained vision path could extract.

## Files
`samples.jsonl` (per episode and frame: all option scores, lab, gripper), `summary.json`, `probe.json`, `image_sensitivity_sim.json` (summary only here; per-record rows and example frames are in the project folder). Scripts: `scripts/droid_zero_shot.py`, `droid_zero_shot_report.py`, `droid_probe.py`, `image_sensitivity.py` in the mushin repo.
