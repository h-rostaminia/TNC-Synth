#!/usr/bin/env python3
"""TNC-Synth non-neural predictor baseline.

Baseline: empirical P(label=1 | task_id, current_step, candidate_capability),
fit on train only. Threshold is selected on validation by maximum F1 and then
frozen for the untouched test set.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def first(d, keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{ln}: {e}") from e
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def normalize_row(r):
    task = first(r, ["task_id", "task", "task_name"])
    step = first(r, ["current_step", "step_idx", "step", "t"])
    cap = first(r, ["candidate_capability", "candidate", "capability", "service"])
    label = first(r, ["future_label", "label", "target", "y"])
    execution_id = first(r, ["execution_id", "run_id", "trajectory_id", "episode_id"])
    if task is None or step is None or cap is None or label is None:
        raise KeyError(
            "Could not infer required fields. Expected task_id/current_step/"
            "candidate_capability/label (or common aliases)."
        )
    try:
        step = int(step)
    except Exception:
        # Keep categorical steps usable if they are strings.
        step = str(step)
    try:
        label = int(label)
    except Exception:
        label = int(float(label))
    if label not in (0, 1):
        raise ValueError(f"Label must be 0/1, got {label!r}")
    return {
        "task_id": str(task),
        "current_step": step,
        "candidate_capability": str(cap),
        "label": label,
        "execution_id": None if execution_id is None else str(execution_id),
    }


def fit(train):
    counts = defaultdict(lambda: [0, 0])
    task_cap = defaultdict(lambda: [0, 0])
    cap_counts = defaultdict(lambda: [0, 0])
    for r in train:
        key = (r["task_id"], r["current_step"], r["candidate_capability"])
        counts[key][1] += 1
        counts[key][0] += r["label"]
        tc = (r["task_id"], r["candidate_capability"])
        task_cap[tc][1] += 1
        task_cap[tc][0] += r["label"]
        c = r["candidate_capability"]
        cap_counts[c][1] += 1
        cap_counts[c][0] += r["label"]
    return counts, task_cap, cap_counts


def predict(rows, fitted):
    counts, task_cap, cap_counts = fitted
    # Hierarchical fallback is only for unseen test groups. Primary predictor is
    # strictly task + current step + candidate capability.
    probs, fallback_level = [], []
    global_pos = sum(v[0] for v in cap_counts.values())
    global_n = sum(v[1] for v in cap_counts.values())
    global_p = global_pos / global_n if global_n else 0.0
    for r in rows:
        key = (r["task_id"], r["current_step"], r["candidate_capability"])
        if key in counts:
            p = counts[key][0] / counts[key][1]
            level = "task_step_capability"
        else:
            tc = (r["task_id"], r["candidate_capability"])
            if tc in task_cap:
                p = task_cap[tc][0] / task_cap[tc][1]
                level = "task_capability_fallback"
            elif r["candidate_capability"] in cap_counts:
                v = cap_counts[r["candidate_capability"]]
                p = v[0] / v[1]
                level = "capability_fallback"
            else:
                p = global_p
                level = "global_fallback"
        probs.append(float(p))
        fallback_level.append(level)
    return np.asarray(probs, dtype=float), fallback_level


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "positive": int(np.sum(y)),
        "negative": int(len(y) - np.sum(y)),
        "positive_rate": float(np.mean(y)),
        "threshold": float(threshold),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "AUROC": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "PR_AUC": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "Brier": float(brier_score_loss(y, p)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    return out


def tune_threshold(y, p):
    # Search all unique prediction values plus tiny offsets so that the selected
    # rule is exactly reproducible as p >= threshold.
    vals = np.unique(p)
    candidates = np.unique(np.concatenate(([0.0, 1.0], vals)))
    best = None
    for t in candidates:
        f1 = f1_score(y, (p >= t).astype(int), zero_division=0)
        rec = recall_score(y, (p >= t).astype(int), zero_division=0)
        prec = precision_score(y, (p >= t).astype(int), zero_division=0)
        key = (f1, rec, prec, -float(t))  # deterministic tie-break
        if best is None or key > best[0]:
            best = (key, float(t), float(f1), float(prec), float(rec))
    return best[1], {"F1": best[2], "precision": best[3], "recall": best[4]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="dataset/predictor_split/train.jsonl")
    ap.add_argument("--val", default="dataset/predictor_split/validation.jsonl")
    ap.add_argument("--test", default="dataset/predictor_split/test.jsonl")
    ap.add_argument("--out", default="results/baseline_frequency")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw_train = load_jsonl(args.train)
    raw_val = load_jsonl(args.val)
    raw_test = load_jsonl(args.test)
    train, val, test = map(lambda rows: [normalize_row(r) for r in rows],
                           [raw_train, raw_val, raw_test])

    # Basic schema report.
    schema = {
        "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
        "train_tasks": sorted({r["task_id"] for r in train}),
        "capabilities": sorted({r["candidate_capability"] for r in train + val + test}),
        "train_steps": sorted({str(r["current_step"]) for r in train}),
    }
    (out / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    fitted = fit(train)
    p_val, fb_val = predict(val, fitted)
    y_val = np.asarray([r["label"] for r in val], dtype=int)
    threshold, tune_info = tune_threshold(y_val, p_val)

    p_test, fb_test = predict(test, fitted)
    y_test = np.asarray([r["label"] for r in test], dtype=int)
    val_m = metrics(y_val, p_val, threshold)
    test_m = metrics(y_test, p_test, threshold)

    fallback_stats = {
        "validation": Counter(fb_val),
        "test": Counter(fb_test),
    }
    fallback_stats = {k: dict(v) for k, v in fallback_stats.items()}

    # Per-capability test breakdown.
    bycap = {}
    for cap in sorted({r["candidate_capability"] for r in test}):
        idx = np.array([r["candidate_capability"] == cap for r in test])
        bycap[cap] = metrics(y_test[idx], p_test[idx], threshold)

    results = {
        "baseline": "empirical_frequency_task_step_capability",
        "definition": "P(label=1 | task_id, current_step, candidate_capability), fit on train only",
        "threshold_selection": "maximize validation F1; deterministic tie-break: recall, precision, lower threshold",
        "threshold": threshold,
        "validation": val_m,
        "test": test_m,
        "test_by_capability": bycap,
        "fallback_usage": fallback_stats,
        "tuning_details": tune_info,
    }
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    with open(out / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["execution_id", "task_id", "current_step", "candidate_capability", "label", "probability", "prediction", "fallback_level"])
        for r, p, fb in zip(test, p_test, fb_test):
            w.writerow([r["execution_id"] or "", r["task_id"], r["current_step"], r["candidate_capability"], r["label"], f"{p:.8f}", int(p >= threshold), fb])

    print("TNC-Synth non-neural baseline completed")
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"validation threshold={threshold:.8f}")
    print(f"VAL F1={val_m['F1']:.4f} AUROC={val_m['AUROC']:.4f} PR-AUC={val_m['PR_AUC']:.4f}")
    print(f"TEST F1={test_m['F1']:.4f} AUROC={test_m['AUROC']:.4f} PR-AUC={test_m['PR_AUC']:.4f}")
    print(f"TEST precision={test_m['precision']:.4f} recall={test_m['recall']:.4f} Brier={test_m['Brier']:.4f}")
    print("test fallback usage:", fallback_stats["test"])
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
