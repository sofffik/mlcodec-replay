# Troubleshooting

Error messages in the words of the program, what causes them, and what to do. `…` stands for a name or a number. On the command line the
same messages begin with `mlcodec-replay:`. If your message is not here, or the advice does not help, please
[open an issue](https://github.com/sofffik/mlcodec-replay/issues/new/choose).

## Installation

### `no working C compiler found for … (try: pip install ziglang)`

The build found neither Clang nor GCC. Install one of them, or run `python -m pip install ziglang`, which contains a compiler. On 64-bit
Windows the [ready package](getting-started.md#install) needs none. On Windows the build uses only Zig: Visual Studio cannot compile this code.

### `mlcodec: the fdl4 library was not found next to the package; reinstall, or build it with build_lib.py`

### `mlcodec.replay: missing or outdated mlreplay library; reinstall, or run build_lib.py`

Python imported the package from the source folder, where the C libraries are not built. Start Python in another folder to use
the installed package, or run `python build_lib.py` in the source folder.

### `the CUDA run-time compiler (NVRTC) of this PyTorch installation was not found`

`gpu_writer()` compiles its kernels when it starts, with the compiler library that belongs to CUDA. Replay looks for it in the folders of
PyTorch, next to them in `nvidia`, and in `/usr/local/cuda*`. Install PyTorch from its CUDA packages, or use `run.async_writer()`.

## Creating and opening a history

### `use an empty directory or Replay.open() for an existing history`

`Replay.create()` never writes over anything. Continue the history with [`Replay.resume()`](resuming.md), or choose a new directory.

### A path that ends with `history.sqlite3`

There is no history in this directory. Check the path. A path without a leading `/` or a drive counts from the current directory.

### `optimizer, parameter groups, names, shapes or modes differ from this history`

The optimizer must be built as it was at creation: the same class, groups, parameter names, shapes, and `foreach`, `fused` and `capturable`.
Common causes:

- `model.named_parameters()` was passed at creation, but not now, or the other way round.
- A wrapper changed the names. `torch.compile` puts `_orig_mod.` before each name, DDP puts `module.`. Pass the names of the same object
  both times.
- A parameter group was added during training. Start a new history for the new layout.

The learning rate and the other numbers may differ. The history sets them.

### `reopen with training=TrainingState(...) to continue this history`

The history was created with a `TrainingState`, and each further step needs one. Pass it as [Resuming](resuming.md) shows. For reading alone
it is not needed.

### `level=… is incompatible with Replay history v…. Omit level to keep the recorded format.`

The form of the steps is fixed when a history is created. Leave out `level`. To change the form, start a new history from a restored step,
see [Storage](storage.md#writer-compression-level).

### `unsupported Replay history version`

A newer version of Replay wrote the history. Update Replay. [Storage](storage.md#writer-compression-level) lists which version reads what.

### `TorchStepRecorder supports AdamW, Adam without weight decay, and SGD`

### `TorchStepRecorder: maximize / amsgrad / differentiable are not supported`

### `TorchStepRecorder: dense float32 parameters only`

### `Replay needs finite, numeric optimizer settings (use a scalar learning rate)`

Your optimizer or model is outside of what Replay can record, see [Compatibility](compatibility.md#what-can-be-recorded). For BF16 training keep
the parameters in FP32 and use `torch.autocast`. For the last message pass `lr` as a number, not as a tensor.

## Recording

### `record() needs gradients: call backward() first`

No parameter has a gradient. Either `backward()` did not run, or `zero_grad()` ran after it. `record()` stands in place of `optimizer.step()`, so
the order is `zero_grad()`, `backward()`, `record()`.

### `unrecorded tensor changes: restore() before recording`

Weights or optimizer state changed since the last recorded step, and Replay did not see how. Common causes:

- `optimizer.step()` is still in the loop. `record()` calls it, so remove yours.
- Weights were changed by hand between two steps, for example loaded, averaged or limited. Do this in `after_step`, which runs before the new
  state is stored.

`run.restore()` returns to the last recorded step.

### `not at the current tip: restore(), branch() or rollback() first`

You restored an earlier step and then called `record()`. Use `run.branch(name="…")` to go on from here, or `run.restore()` to return to the
latest step. The message also appears if another process has added steps to this branch.

### `metrics must be finite scalar numbers`

Pass `loss.item()`, not the tensor `loss`. NaN and infinity are refused. To react to them, use the [training guard](guard.md).

### `replay needs dense float32 tensors matching the parameter shape`

A gradient is sparse or not FP32. Use `sparse=False` for embedding layers.

### `open the history with an optimizer to record updates`

`Replay.open(path)` without an optimizer only reads.

### `wait for explore() or async_writer() to finish before using this handle`

The call was made inside a `with run.async_writer()` or `with run.gpu_writer()` block, or during a search. Leave the block first. To read at the
same time, open a second handle with `Replay.open(path)`.

## Recording from the GPU

### `gpu_writer: …`

| Message | What to do |
| --- | --- |
| `the history needs level="adaptive" of Replay 1.4 or newer` | Pass `level="adaptive"` to `Replay.create()` |
| `the optimizer must be AdamW(fused=True), or Adam(fused=True) without weight decay` | Set `fused=True`. The message also appears if the parameters are on the CPU: move the model to the GPU before you create the optimizer |
| `all parameters must be on one CUDA device` | Use `run.async_writer()` for a model on several devices |
| `parameter … has no elements: leave it out of the optimizer, or use record() or async_writer()` | As the message says |

### `Replay: five steps of this writer took the slower CPU path. The reason for the last one: …`

A warning. The steps are exact, only slower. The first update of a parameter always takes the CPU path. A usual reason for the warning is a
model whose parameters start training one after another.

### `Replay: PyTorch's update differs from the known recipes. This run continues on the slower CPU path, which stores exact corrections.`

A warning. The history is exact. There are two causes:

- Your `after_step` changes the weights. Then the writer cannot use the GPU for these steps.
- The installed PyTorch computes AdamW in a way that this version of Replay does not know. Please
  [report](https://github.com/sofffik/mlcodec-replay/issues/new/choose) the versions of PyTorch and CUDA and the
  GPU.

### `the state changed after record(), and this step could only be stored as a full state: make such changes in after_step`

The writer compares the state in the background, so weights may not change between two `record()` calls. Move the change into `after_step`. This is
exact, but such steps take the slower CPU path.

## Going back and checking

### `step … is unavailable on branch …`

### `unknown branch …`

`run.branches()` lists the branches and the latest step of each.

### `cannot read step … on …: …`

### `history checksum mismatch at step …`

A file is damaged or missing. `run.verify()` shows which steps are affected: all steps up to the next full state after the damage cannot be read. The
others can. [`Replay.resume()`](resuming.md#how-recovery-selects-a-step) or `mlcodec-replay recover` continues from the latest usable step on a new
branch and leaves the damaged one as it is.

### `no recoverable step on …: …`

Not one step of this branch can be read. Try another branch, or a copy of the directory.

### `this step was recorded without its gradient: use Replay.recompute()`

`restore()` cannot reach a step written with `gradient=False`. [`recompute()`](recording.md#steps-without-gradient) can, by training again.

### `step … does not repeat exactly: … arrays differ, first …. Record such training with its gradients`

The error `NotRepeatable`. The training gave other bits than the first time. Check that the batch is the same, on the same type of GPU, and that a `TrainingState`
restores the random generators if the model has Dropout. If it still differs, record with gradients.

### `Replay: going back on the GPU failed (…). The CPU repeats it.`

### `Replay: checking on the GPU failed (…). The CPU repeats it.`

A warning. The brackets name the reason, for example too little free video memory. The result is the same, it only takes longer. `restore(step, device="cpu")`
does not try the GPU.

### `step … is a full checkpoint without a recorded gradient`

`what_if()` needs the gradient of the step, and a full state has none. Choose the step before or after it, or create short histories with
`checkpoint_interval=0`.

## Command line

### `output already exists: …`

Files are never replaced. Choose another name for `--output`.

## Questions

### Recording is slow

Coding on the CPU takes seconds for each step of a large model, [Results](results.md#5-the-coder-and-the-gpu-writer-of-14) has the times. Use
[`gpu_writer()`](recording.md#from-the-gpu) if your optimizer allows it. Otherwise `async_writer()` hides a part of the work.

### The history takes too much space

Create it with `level="adaptive"`. Write full states less often with a larger `checkpoint_interval`: each one takes as much as many steps, but going back
takes longer without it. To keep only the last steps, see [Retention](retention.md). Do not delete files in `objects/`.

### Can I use a gradient scaler?

No. FP16 training with `GradScaler` is not supported, because the scaler calls or skips `optimizer.step()` itself. BF16 autocast needs no scaler.

### Can another machine read the history?

Yes, with NumPy and Replay, without PyTorch and a GPU. Copy the whole directory. [Compatibility](compatibility.md) says which systems were tested.

### Why is the dashboard in Russian?

It has no other language yet. The [command line](command-line.md) prints checks, sizes and events in English as JSON, and `run.metrics()` returns the metrics of
a step.

---

Previous: [Distributed training](distributed.md) · [All pages](README.md) · Next: [API](api.md)
