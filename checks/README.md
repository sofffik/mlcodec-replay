# Replay validation

## Adaptive compression in 1.3

[CPU measurements and trajectory digests](adaptive-1.3.json) cover separate
installs of 1.2.0 and 1.3.0 on the same x86-64 host. Both used Python 3.12,
PyTorch 2.14.1 CPU and NumPy 2.3.5. These runs did not use a GPU. For the GPU see [Results](../docs/results.md).

### In-memory optimizer updates

The digits classifier has 301,066 FP32 parameters. Each row covers four
seeds and 24 measured steps after three warmup steps per seed. The
training code selects Top-K before calling the optimizer in the two sparse
cases. The codec stores every applied gradient value. CPU BF16 autocast
leaves the model and AdamW state in FP32.

| CPU AdamW | Gradient | Bytes per parameter, 1.2 → 1.3 | Median encode ms, 1.2 → 1.3 | Median decode ms, 1.2 → 1.3 |
| --- | --- | ---: | ---: | ---: |
| Fused | Dense | 3.6364 → 3.3090 | 9.36 → 2.88 | 6.56 → 1.94 |
| Fused | BF16 autocast | 1.6161 → 1.3413 | 28.28 → 2.79 | 11.39 → 1.74 |
| Fused | Top 10% | 0.5497 → 0.3784 | 6.12 → 2.72 | 4.47 → 1.62 |
| Fused | Top 1% | 0.1564 → 0.0573 | 5.41 → 1.62 | 3.63 → 1.02 |
| Unfused | Dense | 3.3781 → 3.3219 | 5.35 → 3.19 | 3.77 → 1.96 |
| Unfused | BF16 autocast | 1.3848 → 1.3541 | 16.78 → 3.28 | 7.70 → 1.88 |
| Unfused | Top 10% | 0.4086 → 0.3837 | 4.38 → 3.25 | 2.85 → 1.90 |
| Unfused | Top 1% | 0.0681 → 0.0590 | 3.23 → 2.46 | 1.90 → 1.52 |

The table compares 1.2 balanced with 1.3 adaptive. The timed region covers
only `encode_step` and `load_step` with one thread. Each step includes its
header and all streams. Initial checkpoints, model execution, tensor
capture, optimizer recipe selection, the index, disk and restoration into
live tensors fall outside this measurement.

Each decoder used its own previous output. All 768 measured updates per
configuration matched weights, moments and counters byte for byte. Across
versions, all 32 trajectory digests agreed and the two balanced encoders
produced equal file sizes for every update. The JSON also includes
within-process pairs for 1.3, alternating the order of balanced and
adaptive on identical inputs. Median encoding speedups in those pairs
ranged from 1.14× to 9.56×. The independent version timings can be more
sensitive to changes in host load.

### Training with a background writer

The transformer has 10,524,160 parameters, FP32 AdamW, synthetic tokens,
dropout and a learning-rate scheduler. Both versions used two threads,
two queue slots, `adaptive=True` for the surrounding storage and one
commit per step. Four runs per version alternated which version ran first.
The six updates include both queue drains. Separate timers cover creation,
restart at step three and verification.

| Measure | 1.2 balanced | 1.3 adaptive |
| --- | ---: | ---: |
| Median six updates, seconds (range) | 2.42 (1.82–3.15) | 2.09 (2.04–2.60) |
| Median process CPU seconds for updates | 5.11 | 4.76 |
| Median restart, seconds | 0.773 | 0.822 |
| All history bytes, including base and index | 251,357,855 | 244,439,600 |

Median elapsed time fell 13.5% and history size fell 2.75%. One of four
pairs took longer with 1.3. Median restart time rose by 49 ms. An earlier
three-run pilot before the large-tensor comparison change also showed
no consistent wall-time advantage. These short tests give no guarantee of
a training speedup. All eight final histories reproduced the six updates,
their loss values and the training context at steps three and six.

The separate 1,000-step crash test killed the process during update 500.
With four updates per transaction, step 496 was the last published state.
Replay retrained from that point. All 1,000 updates matched the control,
including a rerun on a branch from step 995.

### Reproduce

Run from the repository root. Install one version per environment. For
1.2 add `--levels balanced` to each codec command and replace
`--level adaptive` with `--level balanced` on the transformer. Use distinct
JSON paths for repeats. The crash command below exercises 1.3.

```bash
python benchmarks/replay_adaptive.py --json fused.json
python benchmarks/replay_adaptive.py --unfused --json unfused.json
python benchmarks/replay_transformer.py --background --level adaptive --json transformer.json
python benchmarks/replay_soak.py --installed --steps 1000 --commit-every 4 --level adaptive --json soak.json
```

## Recording performance in 1.2

[Raw CPU results](recording-1.2.json) compare separately installed Replay
1.1.0 and 1.2.0 on the same host, using Torch 2.14.1 CPU, NumPy 2.3.5 and
adaptive storage. Use the commands under [restart and throughput](#restart-and-throughput)
with each version. The background transformer runs have two queue slots
and publish each step separately. Times include both final queue drains.
They exclude setup, resume and independent validation.

| Transformer, six updates | 1.1 median (range) | 1.2 median (range) | Median elapsed reduction |
| --- | ---: | ---: | ---: |
| Synchronous | 5.25 s (5.20–5.36) | 3.50 s (3.32–3.88) | 33.4% |
| Background | 4.70 s (4.07–5.17) | 2.43 s (2.07–5.51) | 48.4% |

Each timing is based on three runs, with release order alternated. All
twelve histories reproduced all six updates exactly, including after a
restart at step three. One 1.2 background run was slower than all three
1.1 runs. The background results are particularly sensitive to host load.
The new profile used 251,357,855 bytes against 250,149,693 bytes, up 0.48%.
The raw snapshot baseline was 799,837,336 bytes. These measurements cover
a small synthetic batch on a 10,524,160-parameter transformer.

### Small-model crash test

| 1,000 updates | Training with history | Plain control | Last committed step at crash |
| --- | ---: | ---: | ---: |
| 1.1 sync | 13.26 s | 1.27 s | 499 |
| 1.2 sync | 14.54 s | 2.26 s | 499 |
| 1.2 background, groups of four | 11.42 s | 1.56 s | 496 |

These are single runs. Control times also varied, so there is no evidence
of a general synchronous speedup for this small regression model. To
repeat the grouped run, install 1.2 and use a new JSON destination.

```bash
python benchmarks/replay_soak.py --installed --steps 1000 --commit-every 4 --json grouped.json
```

The benchmark flushes the last complete group, queues three more updates
and terminates the process inside update 500. After recovery, 497 through
500 must be computed again. In all runs the independent control matched
each reconstructed optimizer state and loss, and a branch replayed the
last five updates exactly. Recorded time counts the 1,000 committed updates.
It excludes the discarded work and restart. The unit tests also stop a
process inside a group transaction after its second payload and index
insert. Readers still see the last committed group.

## Earlier 1.1 validation

These opt-in checks exercise a separately installed package. The source of
the measurements is in [cpu-results.json](cpu-results.json). All training
in these results used FP32 on a CPU. Timings depend on hardware, storage,
other work on the host and batch size. No benchmark here models multi-node
training, GPU throughput or the cost of storing a production language model.

[The Linux CI run](https://github.com/sofffik/mlcodec/actions/runs/50879686547)
built a wheel from the source distribution and ran the Gloo, callback,
tracker, crash, background transformer, classification and browser checks.
The independent training run there used Torch 2.5.1 CPU and NumPy 1.26.4.
It scored 348/360 on the digits test set versus 349/360 locally. Both
environments exactly reproduced their own predictions on restore.
Retraining with different dependencies can change the trajectory.

## Watch predictions change

From the repository root on Python 3.12, run the following in a fresh environment.
A CPU version of Torch is sufficient. If it is already installed, skip the first
command. In the validation ZIP, install the archive in `dist/` instead of `./replay`.

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install . numpy==2.3.5 scikit-learn==1.8.0
python checks/digits.py example-digits
```

Open `example-digits/studio.html` in a browser. Select a digit and move the
slider to see what the network predicted at a specific step. The upper
graph shows the probability assigned to the correct class after that
update. Confidence under the image refers to the predicted class.
The lower loss curves use the metrics logged before each update.
The test accuracy always refers to the model selected using validation loss.
The prediction panel belongs to this example. The standard Studio API stays
independent of any particular model, dataset or task.

The script picks the first validation image of each class, restores all the
steps of each branch and computes probabilities in evaluation mode. Only
these ten input images and their predictions are added to the report.
The separate history directory contains all weights, optimizer tensors
and recorded training state. To examine exact changes between arbitrary
pairs of steps or fork another branch, run

```bash
python -m mlcodec_replay ui example-digits/history --open
```

Select the winner under the parameter search table. This live UI starts
on `main`, which stops at step 40 by design. The automatic retry continued
on a new branch. The report requires no Python once generated.

### One run with seed 837

- Training used 1,077 images, validation 360 and the held-out test 360.
  The model has 4,810 parameters, GELU and Dropout. Every branch used
  identical mini-batches and the same initial random state at the fork.
- An injected infinite gradient on step 41 caused Replay to preserve
  `main` at 40 and repeat the batch with LR reduced from 0.006 to 0.003.
  Both attempts produced the same pre-update loss.
- Five learning rates ran from step 90 to 130. A separate continuation
  at the original LR matched the corresponding trial byte for byte.
  Validation cross-entropy was 0.20278 at 0.006 and 0.15235 at 0.024,
  a 24.9% reduction for this split. The selected model classified
  349 of 360 held-out images correctly. A newly initialized model restored
  from the winning branch reproduced the test logits byte for byte.
- On the displayed validation example of an eight, the winner predicted
  8 at step 124, 3 at 125 and 8 at 130. The exact trace can depend on
  versions and hardware. Branch IDs are generated on each run.

The example uses scikit-learn's built-in copy of E. Alpaydin and C. Kaynak,
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
(1998), UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The script makes its own stratified split, divides pixels by 16 for training
and changes the scale and palette for display.

## Restart and throughput

Use new output names. The scripts delete their temporary training histories
after checking them. Leave room in the temporary directory for the entire
history, especially if you increase the transformer step count.

```bash
python benchmarks/replay_soak.py --installed --steps 1000 --json soak.json
python benchmarks/replay_transformer.py --json sync.json
python benchmarks/replay_transformer.py --background --json background.json
```

The 11,777-parameter regression run used AdamW, BatchNorm, Dropout and StepLR.
A subprocess exited during step 500 after the optimizer and scheduler ran,
before publication. A fresh trainer resumed at 499. All 1,000 updates matched
uninterrupted PyTorch for weights, moments, counters and losses. Random
state, buffers and scheduler also matched at 499 and 1,000. A branch
repeated the last five updates successfully. This tests a process crash.
It does not simulate loss of power or storage hardware.

The transformer uses three causal attention blocks, width 512, a vocabulary
of 1,024 and batches of four synthetic sequences of 32 tokens. Each run
rebuilt the model and optimizer at step 3. Both modes matched all six
uninterrupted updates exactly, including the losses. The transformer times
are medians of three runs per mode on PyTorch 2.14.1 CPU, NumPy 2.3.5 and
two threads. Regression timings are a single run with one thread.

| Workload | Plain training | Training with Replay | History including index | Raw tensor snapshots |
| --- | ---: | ---: | ---: | ---: |
| Regression, 1,000 steps, sync | 1.286 s | 10.285 s | 63,466,051 B | 141,403,140 B |
| Transformer, 10,524,160 parameters, 6 steps, sync | 0.687 s | 4.583 s | 250,149,693 B | 799,837,336 B |
| Same transformer, background | 0.661 s | 3.484 s | 250,149,693 B | 799,837,336 B |

Time includes forward, backward, the optimizer, the scheduler and any
recording. It excludes initial creation, resume, independent verification
and comparison. The background runs include draining the queue twice.
They took about 24% less time than synchronous recording on this workload.
They still took more than five times as long as plain training. The queue
can contain up to two uncommitted steps, which may be lost on an abrupt
exit. Use `flush()` where a durable boundary matters.

The disk comparison counts initial state, checkpoints, training context
and the history index. Its denominator is all uncompressed weight and
optimizer arrays saved at every step. Results do not predict savings over
a strategy that checkpoints only occasionally.

## Independent package checks

Use a separate environment for the optional SDK tests. Their compatibility
pins include NumPy 1.26.4. Both CPU Torch 2.5.1 and 2.14.1 passed locally.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install . -r checks/requirements-sdk.txt
python checks/trainers.py
python checks/trackers.py
python tests/test_replay_distributed.py --installed -v TestDistributed.test_gloo_ddp
```

- Transformers with Accelerate and Lightning each processed eight
  microbatches using clipping and accumulation. Their initial state and
  four updates matched their respective control runs. The Transformers
  test also restores StepLR. This checks callback recording in these
  configurations. Framework-specific training loop state is outside Replay.
- TensorBoard event logs, local MLflow files and the offline W&B binary
  log yielded the expected loss and accuracy at steps 12 and 14. The W&B
  reader is specific to the pinned SDK. No hosted account is used.
- [Two CPU ranks on Gloo](https://github.com/sofffik/mlcodec/actions/runs/50878727178)
  passed a failed local write, divergent learning rates and loss of a
  history file on one worker. See [the scenarios](../docs/distributed.md).
  A host with network interface restrictions can instead exercise the
  test-only FileStore backend. That check alone does not establish
  Gloo connectivity.

### Browser

Run after generating the digits example. Omit the final option for
only the built-in demo. If Chromium is installed locally, set
`REPLAY_CHROMIUM` to its executable path and skip the browser download.

```bash
python -m pip install playwright==1.62.0
python -m playwright install chromium
python checks/browser.py screenshots --digits example-digits/studio.html
```

Playwright exercised Chromium 143 on desktop and mobile viewports of
1,440 and 390 pixels. It moved through the reports, compared steps on
the local server, forked from 39 and read back each exported NPZ array.
The check rejects unexpected network requests, page errors and horizontal
page overflow. Mobile emulation is a layout and interaction test on Chromium.

### Package build

From the checkout with a C compiler available, run

```bash
python -m pip install build twine
python -m build --outdir dist-replay
python -m twine check --strict dist-replay/*
```

The sdist and Linux wheel passed strict metadata checks. Installation
from the wheel produced a verified 41-state demo on main and a
byte-identical NPZ export of 32 arrays. The local wheel is tagged
`linux_x86_64`, uses FMA and links against glibc symbols up to 2.34.
Use the source package to build for a different machine.
