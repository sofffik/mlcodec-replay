# Architecture

For people who want to change the code. It assumes that you know the words in [Concepts](concepts.md). [CONTRIBUTING](../CONTRIBUTING.md) says how to
build and test.

## Layers

A module mostly uses modules of its own row and the rows below it. The main exception is `_history.py`: methods of `Replay` such as `optimize()`, `guard()` and
`dashboard()` hand the work to the rows above.

| Layer | Modules in `mlcodec_replay/` | Task |
| --- | --- | --- |
| Tools | `__main__.py`, `_server.py`, `_dashboard.py`, `_view.py`, `integrations.py`, `distributed.py`, the demos | Command line, browser interface, callbacks, DDP |
| Decisions | `_guard.py`, `_explore.py`, `_bayes.py`, `_retention.py`, `_what_if.py` | Training guard, search, limits of size, preview |
| History | `_history.py` | The class `Replay`: order of steps, branches, what happens on an error |
| Writers | `_async.py`, `_group.py`, `_gpu/__init__.py` | Background, grouped and GPU recording |
| Reading | `_recovery.py`, `_recompute.py`, `_diff.py`, `_storage.py`, `_gpu/_reader.py` | Verify and resume, train again, compare, read several steps, go back on the GPU |
| Files | `_store.py`, `_metadata.py`, `_base.py`, `_training.py` | SQLite index and `objects/`, metrics, full states, training state |
| Steps | `_step.py`, `_adaptive.py`, `_stream.py`, `_torch.py` | One step as bytes, the coders for each part, the state of a PyTorch optimizer as NumPy arrays |
| Arithmetic | `_native.py`, `_backend.py` | Bindings to the two C libraries |

| Native code | Built as | Contents |
| --- | --- | --- |
| `src_c/replay.c`, which includes `src_c/stream.c` | `mlreplay` | The recipes of the optimizers, the gradient stream, comparison of bits |
| `src_c/fdl4.c`, `src_c/fdl4_tpl.h` | `fdl4` | The general coder for tensors, from [mlcodec](https://github.com/sofffik/mlcodec) |
| `mlcodec_replay/_gpu/kernels.cu` | At run time, with NVRTC | The same recipes and the same gradient stream in CUDA |
| `mlcodec_replay/_gpu/codec.h` | In both | The bit format of the gradient stream |

`import mlcodec_replay` must not import PyTorch, because reading works without it. Modules import it inside the functions that need it. The files in `_gpu/` import it at
the top and are themselves loaded only when they are used.

## The way of a step

`run.record()`, in `_history.py`:

1. Begin a write transaction in SQLite and check that the handle stands at the tip of the branch.
2. Copy weights, moments and gradients to the CPU. Compare the state with the last recorded one, bit for bit.
3. Call `optimizer.step()` and `after_step()`. Copy the new state.
4. Repeat the update on the CPU with the recipe and code the gradient and the corrections (`_encode_parts` in `_step.py`).
5. Write the file under a temporary name, sync it and rename it.
6. Add the step to the index and commit. From here on the step exists. A file without an entry in the index is ignored.

If a step fails after the update began, the state before it is put back.

`run.gpu_writer()` has the same order but moves the work. A kernel reads state and gradient and computes checksums of the present state and of the
predicted next one. A second one codes the gradient. After `optimizer.step()` a third one computes the checksums of the real state. A thread
compares them, copies the coded gradient to the host and does points 5 and 6. If the checksums differ, it stores a full state.

Going back, in `Store.read()`: find the chain of steps from the last full state in the index, load that state, apply the steps one after another, and compare the
checksum of the result with the index. With a CUDA device the chain runs through `_gpu/_reader.py`. If the state does not fit into the
free video memory, it is cut into slices of whole chunks of the gradient stream. Each slice goes through all steps of the chain. The checksums of a parameter that was cut
are the sums of those of its parts.

## Rules that must hold

- **The same bits everywhere.** Files store only the difference to a prediction, so each reader must compute exactly the prediction of the writer. No contraction
  to fused multiply-add that the source does not ask for, no fast-math, no `pow()` or other library function in a reader. The head of `src_c/replay.c` lists the
  rules. A recipe that is in `replay.c` and in `kernels.cu` must give the same bits in both. The bit format has one source, `codec.h`.
- **Old files stay readable.** `MLRSTEP1` is frozen, and a test compares its bytes. A new form gets a new name or version number, so that an older reader refuses it
  with a message.
- **A wrong recipe costs space, never exactness.** Nothing may be left out without a comparison with the real state.
- **Never trust a file.** Check lengths and checksums before use and raise `DecodeError`.
- **The history on disk is the truth.** After an error, the live optimizer returns to the last committed step.

## Add an optimizer

1. Write the recipe in `src_c/replay.c` as a new exported function. Everything that depends on the step number, such as the bias corrections of Adam, is
   computed once in Python and passed in.
2. In `_native.py` add the name to `ADAPTIVE_KINDS`, not to `KINDS`, which belongs to the frozen format. Declare the arguments in `_load()`, and extend `scalars()` and
   `replay()`.
3. In `_torch.py` let `TorchStepRecorder` choose the recipe, only for `level="adaptive"`, because the frozen format does not know it. If the optimizer has state other than `exp_avg`, `exp_avg_sq`, `step` or `momentum_buffer`, extend
   `_snapshot()`, `_restore_plan()` and `_validate()` in `_base.py`.
4. In `_history.py` add new settings to `_settings()`, and settings that change the arithmetic to `_layout()`. `_explore.py` lists the settings that a search may change.
5. A reader of an earlier version does not know the new recipe and refuses such steps. Decide with the maintainer whether the version of the history must change.
6. Test against the real optimizer: every restored step must equal PyTorch bit for bit, also the first step, a parameter without gradient, and values such as NaN and
   infinity. `tests/test_replay_torch.py` and `tests/test_replay_history.py` have examples.

The GPU writer needs the recipe in `kernels.cu` too, in the function `update()`, and its name in `KINDS` of `_gpu/__init__.py`. Without it the other ways of recording still work.

## Test the GPU part

| Test | Needs | Covers |
| --- | --- | --- |
| `tests/test_replay_gpu_logic.py` | No GPU | The decisions of the writer. The kernels are replaced by the C library |
| `tests/test_replay_gpu.py` | A CUDA device, otherwise it is skipped | The kernels, recording, going back, damaged files |

Both compare every restored step with the state that PyTorch had. A green run without a CUDA device therefore says nothing about `kernels.cu`. Write in the pull request
which card and which versions you used.

---

Previous: [Related work](related-work.md) · [All pages](README.md)
