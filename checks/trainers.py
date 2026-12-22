"""Offline CPU checks against real Transformers and Lightning training loops.

Install mlcodec-replay, torch, transformers, accelerate and lightning first.
No checkpoint, tokenizer, dataset, logger or external account is needed.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from importlib.metadata import version
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")

import torch

from mlcodec_replay import Replay, TorchStepRecorder, TrainingState, integrations


def data():
    features = torch.linspace(-1, 1, 64).view(16, 4)
    return features, features.square().sum(dim=1, keepdim=True)


def watch(model, optimizer):
    recorder = TorchStepRecorder(optimizer, model.named_parameters())
    snapshots = [recorder.state()]
    optimizer.register_step_post_hook(lambda *_: snapshots.append(recorder.state()))
    return snapshots


def transformers_train(root, record):
    from transformers import Trainer, TrainingArguments

    class Regression(torch.nn.Linear):
        def forward(self, features, labels):
            scores = super().forward(features)
            return {"loss": (scores - labels).square().mean(), "logits": scores}

    torch.manual_seed(72)
    model = Regression(4, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    snapshots = watch(model, optimizer)
    callback = integrations.transformers_callback(
        root / "history", training=TrainingState(model, scheduler=scheduler),
        checkpoint_interval=3, adaptive=True, threads=1,
    ) if record else None
    args = TrainingArguments(output_dir=str(root / "output"), use_cpu=True, seed=72,
                             per_device_train_batch_size=2, gradient_accumulation_steps=2,
                             max_steps=4, max_grad_norm=0.3, report_to=[], logging_steps=1,
                             save_strategy="no", disable_tqdm=True, dataloader_pin_memory=False)
    rows = [dict(features=x, labels=y) for x, y in zip(*data())]
    trainer = Trainer(model=model, args=args, train_dataset=rows, optimizers=(optimizer, scheduler),
                      callbacks=[callback] if record else [])
    try:
        trainer.train()
    finally:
        if callback:
            callback.close()
    assert trainer.state.global_step == 4 and scheduler.last_epoch == 4
    if record:
        callback.run.restore(2)
        assert scheduler.last_epoch == 2 and optimizer.param_groups[0]["lr"] == 0.01
        callback.run.restore(4)
        assert scheduler.last_epoch == 4 and optimizer.param_groups[0]["lr"] == 0.005
    return snapshots


def lightning_train(root, record):
    import lightning.pytorch as pl

    class Regression(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1)

        def training_step(self, batch, batch_idx):
            features, labels = batch
            return (self.linear(features) - labels).square().mean()

        def configure_optimizers(self):
            return optimizer

    torch.manual_seed(73)
    model = Regression()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
    snapshots = watch(model, optimizer)
    callback = integrations.lightning_callback(
        root / "history", training=TrainingState(model), checkpoint_interval=3, threads=1,
    ) if record else None
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, accumulate_grad_batches=2,
                         gradient_clip_val=0.3, logger=False, default_root_dir=str(root),
                         enable_progress_bar=False, enable_checkpointing=False,
                         enable_model_summary=False, callbacks=[callback] if record else [])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*data()), batch_size=2)
    try:
        trainer.fit(model, train_dataloaders=loader)
    finally:
        if callback:
            callback.close()
    assert trainer.global_step == 4
    return snapshots


def compare(train):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        control = train(root, False)
        actual = train(root, True)
        run = Replay.open(root / "history", threads=1)
        assert len(control) == len(actual) == run.head + 1 == 5
        assert all(row["valid"] for row in run.verify())
        for step, expected in enumerate(control):
            if step:
                assert "loss" in run.metrics(step), (step, run.metrics(step))
            for state in (actual[step], run.restore(step)):
                assert expected.keys() == state.keys()
                for name, parts in expected.items():
                    assert state[name].keys() == parts.keys()
                    for key, array in parts.items():
                        saved = state[name][key]
                        assert array.shape == saved.shape and array.dtype == saved.dtype
                        assert array.tobytes() == saved.tobytes(), (step, name, key)
        print(f"PASS {train.__name__} · 8 microbatches, 4 updates, 5 bit-exact states", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run these checks without Python optimization flags")
    torch.set_num_threads(1)
    for package in ("mlcodec-replay", "torch", "transformers", "accelerate", "lightning"):
        print(package, version(package), flush=True)
    compare(transformers_train)
    compare(lightning_train)
