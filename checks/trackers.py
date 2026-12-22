"""Exercise installed Replay and read the local files produced by each tracker.

Run with no arguments for all three SDKs or pass tracker names individually.
No login, remote tracking endpoint, model download or dataset is needed.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from mlcodec_replay import Replay, integrations


# Dyadic fractions survive TensorBoard's float32 scalar encoding exactly.
EXPECTED = {
    "train/loss": [(12, 0.75), (14, 0.25)],
    "train/accuracy": [(12, 0.5), (14, 0.875)],
}


def history(path):
    weight = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([weight], lr=0.125)
    run = Replay.create(path, optimizer, start_step=10, threads=1)
    for step, loss, accuracy in [(11, 1., 0.), (12, .75, .5), (13, None, None),
                                 (14, .25, .875), (15, .125, 1.)]:
        weight.grad = torch.ones_like(weight)
        metrics = None if loss is None else {"loss": loss, "accuracy": accuracy}
        recorded = run.record(metrics=metrics)
        assert recorded == step
    run.branch(11, name="unrelated")
    weight.grad = torch.zeros_like(weight)
    run.record(metrics={"loss": 99.})
    return Replay.open(path, branch="unrelated")


def export(run, **client):
    count = integrations.export_metrics(run, branch="main", start=12, stop=14,
                                        prefix="train/", **client)
    assert count == 2, count
    assert (run.name, run.step, run.metrics()) == ("unrelated", 12, {"loss": 99.})


def tensorboard(run, root):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    path = root / "events"
    with SummaryWriter(log_dir=str(path)) as writer:
        export(run, tensorboard=writer)
    log = EventAccumulator(str(path), size_guidance={"scalars": 0})
    log.Reload()
    return {key: [(event.step, event.value) for event in log.Scalars(key)]
            for key in log.Tags()["scalars"]}


def mlflow(run, root):
    uri = (root / "mlruns").as_uri()
    os.environ.update(MLFLOW_TRACKING_URI=uri, MLFLOW_REGISTRY_URI=uri,
                      MLFLOW_ENABLE_ASYNC_LOGGING="false", MLFLOW_DISABLE_TELEMETRY="true")
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("replay-check")
    with mlflow.start_run() as active:
        run_id = active.info.run_id
        export(run, mlflow=mlflow)
    reader = MlflowClient(tracking_uri=uri)
    completed = reader.get_run(run_id)
    assert completed.info.status == "FINISHED"
    return {key: sorted((m.step, m.value) for m in reader.get_metric_history(run_id, key))
            for key in completed.data.metrics}


def wandb(run, root):
    os.environ.update(WANDB_MODE="offline", WANDB_DISABLE_GIT="true", WANDB_SILENT="true",
                      WANDB_CONFIG_DIR=str(root / "config"), WANDB_CACHE_DIR=str(root / "cache"),
                      WANDB_DATA_DIR=str(root / "data"), WANDB_DISABLE_CODE="true")
    import wandb
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal.datastore import DataStore

    with wandb.init(project="replay-check", mode="offline", dir=str(root),
                    settings=wandb.Settings(console="off")) as tracker:
        assert tracker.offline
        log = Path(tracker.dir).parent / f"run-{tracker.id}.wandb"
        export(run, wandb=tracker)

    # The SDK's public history API targets the hosted service. Use the pinned
    # SDK's binary reader only here to verify the finished offline run.
    store = DataStore()
    store.open_for_scan(str(log))
    rows = {}
    try:
        while True:
            payload = store.scan_data()
            if payload is None:
                break
            record = wandb_internal_pb2.Record.FromString(payload)
            if record.WhichOneof("record_type") != "history":
                continue
            fields = {item.key or ".".join(item.nested_key): json.loads(item.value_json)
                      for item in record.history.item}
            step = fields.get("_step", record.history.step.num)
            for key, value in fields.items():
                if not key.startswith("_"):
                    rows.setdefault(key, []).append((step, value))
    finally:
        store.close()
    return rows


CHECKS = {"tensorboard": tensorboard, "mlflow": mlflow, "wandb": wandb}


def main():
    if not __debug__:
        raise RuntimeError("Run these checks without Python optimization flags")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trackers", nargs="*", metavar="TRACKER", help=", ".join(CHECKS))
    args = parser.parse_args()
    if not set(args.trackers).issubset(CHECKS):
        parser.error("unknown tracker")
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        run = history(root / "replay")
        for name in args.trackers or CHECKS:
            with patch.dict(os.environ):
                # Ignore inherited SDK login, resume, and remote destination options.
                for key in list(os.environ):
                    if key.startswith(("WANDB_", "MLFLOW_")):
                        del os.environ[key]
                result = CHECKS[name](run, root)
                assert result == EXPECTED, (name, result)
                print(name, json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
