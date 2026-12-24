# Compatibility

What Replay can record, where it runs, and which of this was really tested.

## What can be recorded

| Part | Supported | Not supported |
| --- | --- | --- |
| Optimizer | AdamW. Adam with `weight_decay=0`. SGD with or without momentum and Nesterov | Other optimizers, `amsgrad`, `maximize`, `differentiable`, `step(closure)`, a learning rate given as a tensor |
| Parameters and gradients | Dense FP32 | Parameters stored as BF16 or FP16, sparse gradients |
| Precision of the training | FP32, BF16 autocast | FP16 with a gradient scaler |
| Parallel training | [DDP on the CPU](distributed.md) with Gloo | FSDP, ZeRO, tensor parallelism, groups with NCCL only |

PyTorch has several implementations of the same optimizer (`foreach`, `fused`). All can be recorded. If Replay does not know the arithmetic of one,
the steps are exact and only take more space.

## Which function works with which optimizer

| Function | Optimizer | Parameters are on | With the training guard |
| --- | --- | --- | --- |
| `run.record()` | every supported one | CPU or CUDA | yes, through `guard.record()` |
| `run.async_writer()`, `run.grouped_writer()` | every supported one | CPU or CUDA | no |
| `run.gpu_writer()` | `AdamW(fused=True)`, or `Adam(fused=True)` with `weight_decay=0` | one CUDA device | no |
| [Transformers and Lightning callbacks](integrations.md) | every supported one | CPU or CUDA, one process | no |
| `DistributedReplay` | every supported one | CPU, one complete copy per process | no |

Going back on the GPU works for histories with `level="adaptive"` that Replay 1.4 or newer created. Older ones, and those with the default level, are read by the
CPU. The result is the same.

## What it needs

| | Declared | Tested, with a record in this repository |
| --- | --- | --- |
| Python | 3.8 or newer | 3.12 and 3.13 |
| PyTorch | no minimum | 2.5.1, 2.14.1 and 2.16.0 |
| NumPy | no minimum | 1.26.4, 2.3.5, 2.5.0 and 2.5.5 |
| Processor | x86-64 with FMA, or ARM64 | x86-64, ARM64 (Apple). On ARM64 with Linux only writing and reading one step |
| System | Linux, macOS, 64-bit Windows | Linux, Windows 11, Windows Server 2025, macOS 15 |
| GPU | a CUDA device, with the run-time compiler NVRTC that comes with PyTorch | Tesla T4 with driver 580.82, RTX 4050 Laptop |
| Compiler | Clang, GCC, or Zig from `pip install ziglang`. On Windows only Zig | GCC 13.3 on Linux, Zig on Windows |

"Declared" means that the code is written for it. It is not a promise that somebody tried it. If something in the left column fails for you, that is a bug, please
[report it](https://github.com/sofffik/mlcodec-replay/issues/new/choose).

## What the tests covered

| Version of Replay | Setting | What ran | Record |
| --- | --- | --- | --- |
| 1.4.1, commit 80b0596 | GitHub, x86-64 CPU, Ubuntu and Windows Server 2025, Python 3.12, PyTorch 2.16.0, NumPy 2.5.5 | All 365 tests that need no GPU, on each system | [run](https://github.com/sofffik/mlcodec-replay/actions/runs/51570009602) |
| 1.4.1, commit c803b64 | GitHub, Apple ARM64 CPU, macOS 15, Python 3.12 | The same 365 tests | [run](https://github.com/sofffik/mlcodec-replay/actions/runs/51572072442) |
| 1.4.1, commit 80b0596 | GitHub, ARM64 CPU, Linux, Python 3.12, NumPy 2.2.6, without PyTorch | Writing and reading one fixed step, compared byte for byte, from a built package | [run](https://github.com/sofffik/mlcodec-replay/actions/runs/51570869190) |
| 1.4.1 | Windows 11, RTX 4050 Laptop, Python 3.12, PyTorch 2.5.1 | All tests, on the CPU and on the GPU | [summary](../benchmarks/results/tests_windows_1.4.1.txt) |
| 1.4.1, commit 9d0ce21, before the release | Colab, T4, Python 3.13, PyTorch 2.14.1 with CUDA 13.0 | All tests, on the CPU and on the GPU. One failed because it read the wrong example of the documentation, which was corrected afterwards. Then going back in slices and recording | [third log](../benchmarks/results/recording_t4_9d0ce21.log) |
| 1.4, commits 5a6cd08 and 47fc3ea, before the release | Colab, T4, PyTorch 2.14.1 with CUDA 13.0 | The GPU tests, then recording and going back with Pythia-160m | [first log](../benchmarks/results/recording_t4_d846e6c.log), [second log](../benchmarks/results/recording_t4_47fc3ea.log) |
| 1.3 | x86-64 CPU, Python 3.12.16, PyTorch 2.14.1, NumPy 2.3.5 | Coding of 768 steps for each setting, training with a background writer, a crash test | [adaptive-1.3.json](../checks/adaptive-1.3.json) |
| 1.1 | Linux CPU, PyTorch 2.5.1, NumPy 1.26.4 | DDP with Gloo, callbacks, trackers, crash, browser | [Validation of earlier versions](../checks/README.md#earlier-11-validation) |

The recipes for AdamW and SGD on CUDA were compared with PyTorch 2.5.1 on an RTX 4050, and the newer fused AdamW with PyTorch 2.14.1 on a T4 and an A100. This is noted in
[replay.c](../src_c/replay.c), without a log.

The tests run on GitHub [after every change](https://github.com/sofffik/mlcodec-replay/actions/workflows/tests.yml), on Linux and Windows without a GPU,
and before a release also on macOS. There is no record of
training on ARM64 with Linux, or of a Python version other than 3.12 and 3.13. Nor were the callbacks for Transformers and Lightning tested again after 1.1.

## Which version reads which history

New versions read all older histories. An older version refuses a newer history with a message. [Storage](storage.md#writer-compression-level) has the table.

---

Previous: [API](api.md) · [All pages](README.md) · Next: [Storage](storage.md)
