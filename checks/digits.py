"""Recover a failed AdamW update and tune a classifier on real handwritten digits.

Run python checks/digits.py NEW_DIRECTORY with torch, scikit-learn and
mlcodec-replay installed. The dataset ships with scikit-learn. No remote
service is used. Open studio.html for training curves, or inspect history/
with mlcodec-replay ui. Only the final chosen model sees the held-out test
inputs. The branch scores come from a separate validation set.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

from mlcodec_replay import Replay, TrainingState

SEED = 837
INITIAL_LR = 0.006
FAULT, ANCHOR, END = 41, 90, 130


def build():
    model = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=INITIAL_LR, foreach=False)
    return model, opt


@torch.no_grad()
def dashboard(root, run, x, y, valid, correct, total):
    """Add actual validation predictions at every saved step to this example's report."""
    rows = [next(i for i in valid if y[i].item() == digit) for digit in range(10)]
    images = x[rows]
    probe, _ = build()
    probe.eval()
    traces = {}
    for branch, end in run.branches().items():
        snapshots = run.restore_many(range(end + 1), branch=branch, workers=1)
        points = []
        for step in range(end + 1):
            for name, p in probe.named_parameters():
                p.copy_(torch.from_numpy(snapshots[step][name]["w"]).view_as(p))
            # This model has no BatchNorm or other mutable buffers. Disable
            # Dropout and evaluate the same ten validation images every time.
            scores = probe(images).softmax(dim=1)
            points.append([[int(top), round(float(row[top]), 6), round(float(row[label]), 6)]
                           for label, (row, top) in enumerate(zip(scores, scores.argmax(dim=1)))])
        traces[branch] = points
    payload = dict(images=(images * 16).int().tolist(), traces=traces, winner=run.name,
                   correct=correct, total=total, fault=FAULT, anchor=ANCHOR)
    template = Path(__file__).with_name("digits_panel.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    panel = template.replace("/*DIGITS*/null", encoded)
    path = run.dashboard(root / "studio.html", verify=True)
    page = path.read_text(encoding="utf-8")
    if not page.endswith("</body></html>"):
        raise RuntimeError("unexpected Replay Studio template")
    path.write_text(page[:-len("</body></html>")] + panel + "</body></html>", encoding="utf-8")


def experiment(root, level="balanced"):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    x, y = load_digits(return_X_y=True)
    x = torch.as_tensor(x, dtype=torch.float32) / 16
    y = torch.as_tensor(y, dtype=torch.long)
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    train, valid = train_test_split(train, test_size=0.25, stratify=y[train], random_state=SEED)
    model, opt = build()
    run = Replay.create(root / "history", opt, model.named_parameters(), threads=1,
                        training=TrainingState(model), checkpoint_interval=30, adaptive=True, level=level)
    attempts = []
    criterion = nn.CrossEntropyLoss()

    @torch.no_grad()
    def validate():
        model.eval()
        try:
            return criterion(model(x[valid]), y[valid]).item()
        finally:
            model.train()

    def train_step(number):
        # The absolute step selects the same minibatch across branches.
        # TrainingState restores the dropout stream after rejection or rewind.
        rng = torch.Generator().manual_seed(SEED + number)
        batch = train[torch.randperm(len(train), generator=rng)[:128].numpy()]
        loss = criterion(model(x[batch]), y[batch])
        loss.backward()
        if number == FAULT:
            attempts.append(loss.item())
            if len(attempts) == 1:
                next(model.parameters()).grad.fill_(float("inf"))
        return {"loss": loss.item(), "val_loss": validate()}

    run.guard(spike_factor=None).train_until(FAULT - 1, train_step)
    # A new guard has no earlier "best validation" anchor. It must retry
    # exactly step 41, on a separate branch with a halved learning rate.
    run.guard(spike_factor=None, max_recoveries=1).train_until(ANCHOR, train_step)
    events = run.events()
    if (len(attempts) != 2 or attempts[0] != attempts[1] or len(events) != 1
            or events[0]["reason"] != "nonfinite_gradient" or events[0]["step"] != FAULT - 1
            or run.branches()["main"] != FAULT - 1 or opt.param_groups[0]["lr"] != INITIAL_LR / 2):
        raise AssertionError("unexpected recovery")

    run.branch(ANCHOR, name="original-lr")
    opt.param_groups[0]["lr"] = INITIAL_LR
    for step in range(ANCHOR + 1, END + 1):
        opt.zero_grad(set_to_none=True)
        run.record(metrics=train_step(step))
    baseline = validate()
    result = run.optimize(ANCHOR, horizon=END - ANCHOR, train_step=train_step, evaluate=validate,
                          search_space={"lr": [0.001, INITIAL_LR / 2, INITIAL_LR, 0.012, 0.024]})
    # The matching search trial should duplicate the manual continuation.
    reference = next(t for t in result.trials if t.params["lr"] == INITIAL_LR)
    diff = run.diff(END, END, other_branch=reference.branch)
    if (reference.score != baseline or run.name != "original-lr" or validate() != baseline
            or any(p["changed"] for parts in diff["tensors"].values() for p in parts.values())):
        raise AssertionError("baseline and matching trial diverged")
    run.checkout(result.best_branch)
    if run.step != END or validate() != result.best_score or result.best_score > baseline:
        raise AssertionError("invalid validation winner")

    # Evaluate the winner once. A fresh model must reproduce its logits byte for byte.
    with torch.no_grad():
        logits = model.eval()(x[test])
        correct = (logits.argmax(dim=1) == y[test]).sum().item()
        fresh, fresh_opt = build()
        restored = Replay.resume(root / "history", fresh_opt, fresh.named_parameters(),
                                 training=TrainingState(fresh), branch=result.best_branch, threads=1)
        again = fresh.eval()(x[test])
        if (restored.name != result.best_branch or restored.step != END
                or logits.numpy().tobytes() != again.numpy().tobytes()):
            raise AssertionError("restored model changed test predictions")

    dashboard(root, restored, x, y, valid, correct, len(test))
    return {
        "versions": {key: version(key) for key in ("mlcodec-replay", "torch", "numpy", "scikit-learn")},
        "dataset": "sklearn.datasets.load_digits", "seed": SEED, "device": "cpu", "level": level,
        "split": {"train": len(train), "validation": len(valid), "test": len(test)},
        "injected_gradient_fault": FAULT, "attempt_losses": attempts, "event": events[0],
        "search_start": ANCHOR, "end": END, "baseline_lr": INITIAL_LR,
        "baseline_validation_loss": baseline, "baseline_trial_byte_identical": True,
        "trials": [{"lr": t.params["lr"], "validation_loss": t.score, "branch": t.branch}
                   for t in result.trials],
        "selected_branch": result.best_branch, "selected_lr": result.best_params["lr"],
        "selected_validation_loss": result.best_score, "test_correct": correct,
        "test_accuracy": correct / len(test), "restored_test_logits_byte_identical": True,
        "storage": run.storage(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--level", choices=("adaptive", "balanced"), default="balanced")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.dumps(experiment(args.output, args.level), indent=2, allow_nan=False)
    (args.output / "result.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
