# Use cases

What was run on real models and data, what should work but was not tried, and what Replay is the wrong tool for.

| Status | Meaning |
| --- | --- |
| **Verified** | Run with a real model or real data of this kind. The result is linked |
| **Plausible** | There is a technical reason to expect it to work, but it was only tried on small made-up models, or not at all |
| **Not suitable** | Use something else |

| Domain | Who needs it | Problem | How to use this | Status | Evidence |
| --- | --- | --- | --- | --- | --- |
| Training of language models on one GPU | Researchers who study a run step by step | Full copies of every step do not fit on the disk | [`gpu_writer()`](recording.md#from-the-gpu) | **Verified** | Pythia-160m on WikiText-2, BF16 and FP32, one T4, every restored step exact: [results](results.md#5-the-coder-and-the-gpu-writer-of-14) |
| Steps that cannot be computed again | Anyone whose data stream is gone, or who changed the batch split or the machine | Training again gives other bits | [`restore()`](restoring.md) | **Verified** | Same model: other bits with a split batch and on the CPU, while the history came back without GPU, code and data: [results](results.md#6-can-the-step-be-computed-again-instead) |
| Crash of a training process | Anyone who trains on machines that can go away | Work since the last checkpoint is lost, and the restart is not the same run | [`Replay.resume()`](resuming.md) | **Verified** | Pythia-160m killed in step 28 and resumed at 27, state and next step exact, with version 1.3: [results](results.md#4-before-14-going-back-on-the-cpu). Small runs with the current version: [example](../examples/resume_after_crash.py) |
| Small models on the CPU, teaching | Students and teachers who want to see how a network learns | What did the network predict at step 20? | [Dashboard](dashboard.md), `checks/digits.py` | **Verified** | A classifier of handwritten digits, version 1.1: [validation](../checks/README.md#watch-predictions-change) |
| A run that breaks | Anyone who sees a jump of the loss or NaN | Go back before the damage, not to the last checkpoint | [`restore()` and `branch()`](restoring.md), [training guard](guard.md) | **Plausible** | Exact return is verified on the real model. The damage itself was only made in small networks: [example](../examples/broken_run.py) |
| Comparing settings from one point | Anyone who asks "what if the learning rate had been lower from here?" | Two runs differ in more than the setting | [`branch()`](restoring.md), [settings search](search.md) | **Plausible** | Small networks only |
| Fine-tuning with adapters (LoRA) | Anyone who trains few parameters of a large model | Keep every step of the adapter | Give only the trained parameters to the optimizer; keep the frozen ones yourself | **Plausible** | Only the parameters of the optimizer are recorded. Not tried |
| Looking for faulty hardware | Operators who suspect silent errors of a GPU | In which step did the bits change? | [`gpu_writer(gradient=False)` and `recompute()`](recording.md#steps-without-gradient) | **Plausible** | 24 steps of Pythia-160m were computed again and compared. No faulty card was at hand |
| Several GPUs with FSDP, ZeRO or tensor parallelism | Teams with large models | Record a sharded optimizer | The checkpoints of your framework | **Not suitable** | [Not supported](compatibility.md#what-can-be-recorded) |
| Training that repeats bit for bit | Anyone short of disk space | Every step should be available | A full copy every 12 steps or less often, and computing again | **Not suitable** | Replay needs more space there: [comparison](results.md#7-full-cost-against-snapshots-with-recomputation) |
| Only the final model matters | Most trainings | Keep the result | `torch.save`, safetensors | **Not suitable** | A history costs time and space |
| Proof of how a model was trained | Auditors, buyers of models | Someone may have changed the record | Signatures and an independent repetition | **Not suitable** | Checksums [find damage, not forgery](../SECURITY.md) |

Used it for something that is not in the table? [Tell us](https://github.com/sofffik/mlcodec-replay/issues), also when it did not work.

---

Previous: [Questions](faq.md) · [All pages](README.md) · Next: [API](api.md)
