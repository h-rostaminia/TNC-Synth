#!/usr/bin/env python3
"""
TNC-Synth Residual Trajectory Predictor.

Model:
    baseline probability -> logit prior
    trajectory GRU -> residual correction
    final_logit = baseline_logit + trajectory_residual

This is the principled learned analogue of the successful hybrid diagnostic.
The baseline prior is fit on TRAIN only. No validation/test labels are used
during training. The decision threshold is selected on VALIDATION only.

CPU-safe for the current dataset.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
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
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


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
    return rows


def norm(r):
    return {
        "execution_id": str(r["execution_id"]),
        "task_id": str(r["task_id"]),
        "current_step": int(r["current_step"]),
        "trajectory": [str(x) for x in r["trajectory"]],
        "candidate_capability": str(r["candidate_capability"]),
        "label": int(r["future_label"]),
    }


def fit_frequency(train):
    counts = defaultdict(lambda: [0, 0])
    task_cap = defaultdict(lambda: [0, 0])
    cap_counts = defaultdict(lambda: [0, 0])

    for r in train:
        k = (r["task_id"], r["current_step"], r["candidate_capability"])
        counts[k][0] += r["label"]
        counts[k][1] += 1
        tc = (r["task_id"], r["candidate_capability"])
        task_cap[tc][0] += r["label"]
        task_cap[tc][1] += 1
        cap = r["candidate_capability"]
        cap_counts[cap][0] += r["label"]
        cap_counts[cap][1] += 1
    return counts, task_cap, cap_counts


def predict_frequency(rows, fitted):
    counts, task_cap, cap_counts = fitted
    gpos = sum(v[0] for v in cap_counts.values())
    gn = sum(v[1] for v in cap_counts.values())
    gp = gpos / gn if gn else 0.5

    probs = []
    for r in rows:
        k = (r["task_id"], r["current_step"], r["candidate_capability"])
        if k in counts:
            a, n = counts[k]
        else:
            tc = (r["task_id"], r["candidate_capability"])
            if tc in task_cap:
                a, n = task_cap[tc]
            elif r["candidate_capability"] in cap_counts:
                a, n = cap_counts[r["candidate_capability"]]
            else:
                probs.append(gp)
                continue
        probs.append(a / n)
    return np.asarray(probs, dtype=np.float32)


def build_vocab(train):
    toks = set()
    caps = set()
    max_step = 0
    for r in train:
        toks.update(r["trajectory"])
        caps.add(r["candidate_capability"])
        max_step = max(max_step, r["current_step"])
    token_to_id = {"<PAD>": 0, "<UNK>": 1}
    for tok in sorted(toks):
        if tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)
    cap_to_id = {"<UNK>": 0}
    for cap in sorted(caps):
        if cap not in cap_to_id:
            cap_to_id[cap] = len(cap_to_id)
    return token_to_id, cap_to_id, max_step + 1


class ResidualDataset(Dataset):
    def __init__(self, rows, baseline_p, token_to_id, cap_to_id):
        unk = token_to_id["<UNK>"]
        cap_unk = cap_to_id["<UNK>"]
        self.items = []
        for r, bp in zip(rows, baseline_p):
            seq = [token_to_id.get(x, unk) for x in r["trajectory"]]
            self.items.append((
                torch.tensor(seq, dtype=torch.long),
                torch.tensor(r["current_step"], dtype=torch.long),
                torch.tensor(cap_to_id.get(r["candidate_capability"], cap_unk), dtype=torch.long),
                torch.tensor(float(bp), dtype=torch.float32),
                torch.tensor(float(r["label"]), dtype=torch.float32),
            ))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    seqs, steps, caps, basep, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    x = torch.zeros((len(seqs), int(lengths.max())), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
    return (
        x,
        lengths,
        torch.stack(steps),
        torch.stack(caps),
        torch.stack(basep),
        torch.stack(labels),
    )


class ResidualGRU(nn.Module):
    def __init__(self, vocab_size, cap_size, step_size,
                 token_dim=64, hidden_dim=96, cap_dim=16, step_dim=16,
                 dropout=0.10):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, token_dim, padding_idx=0)
        self.gru = nn.GRU(token_dim, hidden_dim, batch_first=True)
        self.cap_emb = nn.Embedding(cap_size, cap_dim)
        self.step_emb = nn.Embedding(step_size, step_dim)
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_dim + cap_dim + step_dim, 96),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 1),
        )
        # Start exactly at the baseline prior: residual = 0.
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def forward(self, x, lengths, steps, caps, baseline_p):
        emb = self.token_emb(x)
        packed = pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)
        h = h[-1]
        z = torch.cat([h, self.cap_emb(caps), self.step_emb(steps)], dim=1)
        delta = self.residual_head(z).squeeze(1)

        eps = 1e-5
        bp = torch.clamp(baseline_p, eps, 1.0 - eps)
        base_logit = torch.log(bp / (1.0 - bp))
        final_logit = base_logit + delta
        return final_logit, delta


def evaluate(model, loader, device):
    model.eval()
    ys, ps, deltas = [], [], []
    with torch.no_grad():
        for x, lengths, steps, caps, bp, y in loader:
            logits, delta = model(
                x.to(device),
                lengths.to(device),
                steps.to(device),
                caps.to(device),
                bp.to(device),
            )
            ps.extend(torch.sigmoid(logits).cpu().numpy())
            ys.extend(y.numpy())
            deltas.extend(delta.cpu().numpy())
    return np.asarray(ys, dtype=int), np.asarray(ps, dtype=float), np.asarray(deltas, dtype=float)


def make_metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "AUROC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "threshold": float(threshold),
    }


def tune_threshold(y, p):
    cand = np.unique(np.concatenate(([0.0, 1.0], p)))
    best = None
    for t in cand:
        pred = (p >= t).astype(int)
        f = f1_score(y, pred, zero_division=0)
        r = recall_score(y, pred, zero_division=0)
        q = precision_score(y, pred, zero_division=0)
        key = (f, r, q, -float(t))
        if best is None or key > best[0]:
            best = (key, float(t))
    return best[1]


def save_predictions(path, rows, y, p, delta, threshold):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "execution_id", "task_id", "current_step",
            "candidate_capability", "label",
            "baseline_probability", "residual_probability",
            "residual_logit_delta", "prediction"
        ])
        for r, yy, pp, dd in zip(rows, y, p, delta):
            w.writerow([
                r["execution_id"], r["task_id"], r["current_step"],
                r["candidate_capability"], int(yy),
                "", f"{pp:.8f}", f"{dd:.8f}", int(pp >= threshold)
            ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="dataset/predictor_split/train.jsonl")
    ap.add_argument("--val", default="dataset/predictor_split/validation.jsonl")
    ap.add_argument("--test", default="dataset/predictor_split/test.jsonl")
    ap.add_argument("--out", default="results/residual_gru")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = [norm(r) for r in load_jsonl(args.train)]
    val = [norm(r) for r in load_jsonl(args.val)]
    test = [norm(r) for r in load_jsonl(args.test)]

    fitted = fit_frequency(train)
    bp_train = predict_frequency(train, fitted)
    bp_val = predict_frequency(val, fitted)
    bp_test = predict_frequency(test, fitted)

    token_to_id, cap_to_id, step_size = build_vocab(train)
    vocab = {
        "token_to_id": token_to_id,
        "cap_to_id": cap_to_id,
        "step_vocab_size": step_size,
    }
    (out / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    train_ds = ResidualDataset(train, bp_train, token_to_id, cap_to_id)
    val_ds = ResidualDataset(val, bp_val, token_to_id, cap_to_id)
    test_ds = ResidualDataset(test, bp_test, token_to_id, cap_to_id)

    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    device = torch.device("cpu")
    model = ResidualGRU(len(token_to_id), len(cap_to_id), step_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    best_pr = -1.0
    best_epoch = 0
    wait = 0

    y_val = np.asarray([r["label"] for r in val], dtype=int)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, lengths, steps, caps, bp, y in train_loader:
            opt.zero_grad()
            logits, _ = model(
                x.to(device), lengths.to(device), steps.to(device),
                caps.to(device), bp.to(device)
            )
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            losses.append(float(loss.item()))

        yv, pv, dv = evaluate(model, val_loader, device)
        pr = average_precision_score(yv, pv)
        auc = roc_auc_score(yv, pv)
        thr = tune_threshold(yv, pv)
        f1 = f1_score(yv, pv >= thr, zero_division=0)

        print(
            f"epoch={epoch:02d} train_loss={np.mean(losses):.5f} "
            f"val_PR-AUC={pr:.4f} val-AUROC={auc:.4f} "
            f"val-F1={f1:.4f} threshold={thr:.6f}"
        )

        if pr > best_pr + 1e-5:
            best_pr = pr
            best_epoch = epoch
            wait = 0
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch},
                out / "model.pt"
            )
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    ck = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])

    yv, pv, dv = evaluate(model, val_loader, device)
    yt, pt, dt = evaluate(model, test_loader, device)
    threshold = tune_threshold(yv, pv)

    val_m = make_metrics(yv, pv, threshold)
    test_m = make_metrics(yt, pt, threshold)
    base_val_thr = tune_threshold(y_val, bp_val)
    base_test_m = make_metrics(y_val, bp_val, base_val_thr)
    y_test = np.asarray([r["label"] for r in test], dtype=int)
    base_test_metrics = make_metrics(y_test, bp_test, base_val_thr)

    report = {
        "device": str(device),
        "seed": SEED,
        "best_epoch": best_epoch,
        "validation_threshold": threshold,
        "architecture": "final_logit = baseline_logit + GRU_trajectory_residual",
        "validation": {
            "residual_gru": val_m,
            "frequency_baseline": base_val_thr,
        },
        "test": {
            "residual_gru": test_m,
            "frequency_baseline": base_test_metrics,
        },
        "mean_residual_logit_delta": {
            "all_test": float(np.mean(dt)),
            "positive_test": float(np.mean(dt[yt == 1])) if np.any(yt == 1) else None,
            "negative_test": float(np.mean(dt[yt == 0])) if np.any(yt == 0) else None,
        }
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Include baseline probability in the residual prediction file.
    with open(out / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "execution_id", "task_id", "current_step",
            "candidate_capability", "label",
            "baseline_probability", "residual_probability",
            "residual_logit_delta", "prediction"
        ])
        for r, y0, bp, pp, dd in zip(test, yt, bp_test, pt, dt):
            w.writerow([
                r["execution_id"], r["task_id"], r["current_step"],
                r["candidate_capability"], int(y0),
                f"{bp:.8f}", f"{pp:.8f}", f"{dd:.8f}",
                int(pp >= threshold)
            ])

    config = {
        "token_dim": 64,
        "hidden_dim": 96,
        "cap_dim": 16,
        "step_dim": 16,
        "dropout": 0.10,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "step_vocab_size": step_size,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("TNC-Synth residual trajectory predictor completed")
    print(
        f"device={device} train={len(train)} val={len(val)} test={len(test)} "
        f"best_epoch={best_epoch}"
    )
    print(
        f"VAL residual-GRU: F1={val_m['F1']:.4f} "
        f"AUROC={val_m['AUROC']:.4f} PR-AUC={val_m['PR_AUC']:.4f}"
    )
    print(
        f"TEST residual-GRU: F1={test_m['F1']:.4f} "
        f"AUROC={test_m['AUROC']:.4f} PR-AUC={test_m['PR_AUC']:.4f}"
    )
    print(
        f"TEST baseline: F1={base_test_metrics['F1']:.4f} "
        f"AUROC={base_test_metrics['AUROC']:.4f} PR-AUC={base_test_metrics['PR_AUC']:.4f}"
    )
    print(
        f"mean residual delta: all={np.mean(dt):.4f} "
        f"pos={np.mean(dt[yt==1]):.4f} neg={np.mean(dt[yt==0]):.4f}"
    )
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
