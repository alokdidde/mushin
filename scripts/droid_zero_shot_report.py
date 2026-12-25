"""Summarise ``scripts/droid_zero_shot.py`` output: AUROC of Mushin's scores for DROID success,
against shortcut baselines (episode length, lab building, operator, image statistics).

    python scripts/droid_zero_shot_report.py runs/droid_zero_shot/samples.jsonl \
        --frames-dir droid_cache --out runs/droid_zero_shot/summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder


def bootstrap_ci(y: np.ndarray, s: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            stats.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(np.percentile(stats, 2.5)), 3), round(float(np.percentile(stats, 97.5)), 3)]


def auroc(y: np.ndarray, s: np.ndarray) -> dict:
    return {"auroc": round(float(roc_auc_score(y, s)), 3), "ci95": bootstrap_ci(y, s)}


def within_group_auroc(y: np.ndarray, s: np.ndarray, groups: list[str]) -> dict:
    """Mean AUROC inside groups that hold both outcomes, weighted by pairs."""
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    total, pairs, used = 0.0, 0, 0
    for idx in by.values():
        yy, ss = y[idx], s[idx]
        if yy.min() == yy.max():
            continue
        p = int(yy.sum() * (len(yy) - yy.sum()))
        total += roc_auc_score(yy, ss) * p
        pairs += p
        used += 1
    return {"auroc": round(total / pairs, 3) if pairs else None, "groups": used,
            "pairs": pairs}


def cv_scores(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    model = LogisticRegression(max_iter=2000, C=1.0)
    return cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.samples.open()]
    points = sorted({r["point"] for r in rows}, key=["start", "middle", "end"].index)
    summary: dict = {"episodes": len({r["episode_index"] for r in rows}), "points": {}}

    for point in points:
        rs = sorted((r for r in rows if r["point"] == point), key=lambda r: r["episode_index"])
        y = np.array([r["success"] for r in rs], dtype=int)
        scores = {
            "p_success_pick_and_place": [r["p_success"]["pick-and-place@1"] for r in rs],
            "p_success_max_skill": [max(r["p_success"].values()) for r in rs],
            "p_success_mean_skill": [np.mean(list(r["p_success"].values())) for r in rs],
            "p_not_abstain": [1 - r["p_choice"]["abstain"] for r in rs],
        }
        result: dict = {"n": len(y), "successes": int(y.sum()), "mushin": {}, "baselines": {}}
        buildings = [r["building"] for r in rs]
        grippers = [r["gripper_state"] for r in rs]
        holding = np.array([g == "holding" for g in grippers])
        result["holding_share"] = {"success": round(float(holding[y == 1].mean()), 3),
                                   "failure": round(float(holding[y == 0].mean()), 3)}
        for name, s in scores.items():
            s = np.array(s)
            entry = auroc(y, s)
            # A score below 0.5 that is significant still says the model reads the frames.
            entry["within_building"] = within_group_auroc(y, s, buildings)
            # The gripper state is the one text field taken from DROID; this keeps only what the
            # frames add on top of it.
            entry["within_gripper_state"] = within_group_auroc(y, s, grippers)
            entry["spread"] = {"min": round(float(s.min()), 4), "max": round(float(s.max()), 4),
                               "std": round(float(s.std()), 5)}
            entry["mean_success"] = round(float(s[y == 1].mean()), 4)
            entry["mean_failure"] = round(float(s[y == 0].mean()), 4)
            result["mushin"][name] = entry

        # Shortcut baselines on the same episodes (cross-validated where they are fitted).
        length = np.array([r["length"] for r in rs], dtype=float)
        result["baselines"]["episode_length"] = auroc(y, length)
        cats = np.array([[r["building"], r["collector"]] for r in rs])
        onehot = OneHotEncoder(handle_unknown="ignore").fit_transform(cats)
        result["baselines"]["lab_building_and_operator_cv"] = auroc(y, cv_scores(onehot, y))
        grip = np.array([[r["gripper_position"]] for r in rs])
        result["baselines"]["gripper_position_cv"] = auroc(y, cv_scores(grip, y))
        summary["points"][point] = result

    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
