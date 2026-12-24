# Questions

Error messages are on another page: [Troubleshooting](troubleshooting.md).

## Choosing a tool

### How can I go back to an exact earlier step of a PyTorch training run?

Record every step with `run.record()` in place of `optimizer.step()`, then call `run.restore(step)`. Weights, moments and counters come back bit for
bit. Without such a recording you can only go back to the last checkpoint that you saved.

### My loss exploded. Can I go back to the step before it?

Yes, if the run was recorded. Look for the jump in `run.metrics(step=s)`, restore a step some way before it, make a branch and train on. Leave some room: a bad
update shows in the loss only one or a few steps later. [examples/broken_run.py](../examples/broken_run.py) does this. The [training guard](guard.md) can
retry a bad step by itself.

### How is this different from saving a checkpoint every step?

It stores about 13 times less. A full copy with AdamW takes 12 bytes per parameter, a recorded BF16 step 0.92 and an FP32 step 2.44
([results](results.md)). Going back takes longer than loading one file: on a T4 about 3 s for the last full copy and 0.13 s for each step after it.

### Why not save rarely and compute the steps again?

If your training repeats bit for bit, do that: a full copy every 12 steps or less often, plus recomputation, needs no more space and slows the training less.
Replay is for the other cases: the data stream is gone, the same code gives other bits, or the reader has no GPU, no model code or no data.
[The comparison](results.md#7-full-cost-against-snapshots-with-recomputation) has the numbers.

### How does it differ from `torch.save` and `torch.distributed.checkpoint`?

They write the state once, and you decide how often. Replay writes what changed in every step. Use them for the final model and for
sharing it. In our run on a T4 `torch.save` of every step added 2.4 s to a step, `gpu_writer()` 40-100 ms.

### How does it differ from Weights & Biases, MLflow or TensorBoard?

They keep curves, settings and files that you upload. Replay keeps the state of the model and the optimizer at every step. They work together:
[`export_metrics`](integrations.md#tensorboard-mlflow-and-weights--biases) sends recorded numbers to all three.

### How does it differ from LowDiff and other research on gradient checkpoints?

Storing gradients and running the optimizer again was published before Replay, by LowDiff and others. LowDiff trains with a reduced gradient; Replay changes nothing in the
training and checks every step bit for bit. None of the published systems was measured here. [Related work](related-work.md) lists them with their own numbers.

## Using it

### Does it change my training?

No. It calls your optimizer once, and the bits of the training are those of PyTorch. It takes time: on a T4 40-100 ms a step from the GPU. Recording on the CPU path is much slower
for large models.

### Which optimizers work?

AdamW, Adam without weight decay, and SGD with or without momentum. Others do not work yet. [Compatibility](compatibility.md) has the details, and
[Architecture](architecture.md#add-an-optimizer) says how to add one.

### Does it work with mixed precision?

With BF16 autocast, yes. The parameters must be FP32. Parameters stored as BF16 or FP16 and the gradient scaler for FP16 are not supported.

### Does it work on several GPUs, with FSDP or DeepSpeed ZeRO?

No. Recording from the GPU needs all parameters on one card. There is support for [DDP on the CPU](distributed.md) only.

### Does it work with Hugging Face Trainer or Lightning?

There are [callbacks](integrations.md) for both. They were tested with version 1.1 on the CPU and not again since then, so try a short run first.

### How much disk space does a run need?

For BF16 training with AdamW about 0.94 bytes per parameter and step, plus 12 bytes per parameter for every full copy (every 100 steps in the measured run). For 162 million parameters
that is 170 GB for 1000 steps. [Retention](retention.md) keeps only the latest steps.

### Can I open a history without a GPU, and without PyTorch?

Yes. NumPy is enough for reading. The CPU gives the same bits as the GPU, only more slowly: 0.79 s instead of 0.13 s a step in our run.

### Do random numbers, BatchNorm and the data position come back too?

Yes, if you create the history with a [`TrainingState`](resuming.md). Without it only the parameters and the optimizer come back.

### Is it safe to open a history from someone else?

Read [SECURITY.md](../SECURITY.md) first. Checksums find damage. They do not show who made a file, and they do not protect from forgery.

### How large a model was tested?

162 million parameters, on one T4. Larger models and newer cards have not been measured.

### Is it free?

For personal use, study, research and noncommercial organisations, yes. Companies can evaluate it free for 60 days, without production use. Other commercial
use needs a paid licence, see [COMMERCIAL.md](../COMMERCIAL.md).

---

Previous: [Troubleshooting](troubleshooting.md) · [All pages](README.md) · Next: [Use cases](use-cases.md)
