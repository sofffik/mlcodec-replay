# Contributing

## Report a bug

The [code of conduct](CODE_OF_CONDUCT.md) applies here.

Look into [Troubleshooting](docs/troubleshooting.md) first. Then open [an issue](https://github.com/sofffik/mlcodec-replay/issues/new/choose) with the version of Replay, PyTorch and the GPU, the smallest
example that shows the problem, and the whole error message. Wrong bits after `restore()` are always a bug.

## Change the code

Talk about larger changes in an issue first. Contributions can only be accepted from people who agree in writing that the author may
distribute them under this licence and under commercial licences, see [LICENSE.md](LICENSE.md).

## Set up and test

```bash
python -m pip install numpy torch pytest zstandard
python -m pip install ziglang           # only on Windows, or without Clang and GCC
python build_lib.py                     # again after every change in src_c
python -m pytest -q tests               # the GPU tests are skipped without CUDA
```

A change is ready when:

1. All tests pass, on a CUDA device too if it touches `mlcodec_replay/_gpu`.
2. Old histories still read. `tests/test_format_frozen.py` holds the frozen formats.
3. A new claim about speed or size has a script and a raw log in `benchmarks/`.
4. `python tools/api_docs.py` was run after a change of a public function.

## Where things are

| Path | Contents |
| --- | --- |
| `mlcodec_replay/` | The package |
| `mlcodec_replay/_gpu/` | CUDA kernels, GPU writer and reader |
| `src_c/` | The coders and the optimizer replay in C |
| `tests/` | Tests, also of the examples and links in the documentation |
| `benchmarks/` | Measurement scripts, expectations and raw logs |
| `checks/` | Longer validation runs |
| `docs/` | Documentation. `docs/api.md` is generated |

[Architecture](docs/architecture.md) explains the modules, the way of a step through them, and how to add an optimizer.

## Check the restart

With the native libraries built, run the restart checks.

```bash
python -m unittest discover -s tests -p 'test_replay_restart.py'
```

The test writer exits abruptly after step 17. A fresh trainer checks every
remaining loss, parameter, BatchNorm buffer, AdamW moment and counter through
step 40 against an uninterrupted run. The suite also injects a failed write
at a scheduler change and retries that batch. Both paths exercise synchronous
and background recording.

## Measure

### On the GPU

```bash
python benchmarks/recording.py --mode gpu --work run-dir --profile
python benchmarks/going_back.py --work run-dir --steps 24
```

Both train Pythia-160m on WikiText-2 and need `datasets` and `transformers`. `benchmarks/tables.py` prints tables from their logs.

### Compression levels on the CPU

From the repository root, with the package, PyTorch and scikit-learn installed, use fresh JSON filenames for each run.

```bash
python benchmarks/replay_adaptive.py --json paired.json
python benchmarks/replay_transformer.py --level balanced --json balanced.json
python benchmarks/replay_transformer.py --level adaptive --json adaptive.json
```

The first script times in-memory encoding and decoding of identical CPU AdamW
updates and checks the recovered tensors bit for bit. It tests dense gradients,
BF16 autocast and two training variants that keep the largest 1% or 10% of
gradient magnitudes per tensor. The benchmark applies that filtering before
the optimizer update. Replay itself never prunes gradients.

The transformer commands measure training with indexed histories, including
disk writes. They report creation, restart and verification times separately.
Compare `storage.disk_bytes` and `elapsed_seconds.recorded_updates` over
multiple runs. Add `--background` to both commands to test queued writes.

### The first step format

The repository includes a seeded PyTorch training benchmark. From the source checkout
with PyTorch and NumPy installed, run

```bash
python build_lib.py
python benchmarks/replay_training.py --steps 32 --width 2048 --batch 64
python benchmarks/replay_training.py --steps 32 --width 2048 --batch 64 --bf16
```

For CUDA, add `--device cuda --fused`. The benchmark checks the weights, both moments
and counters for every parameter after every update. It then restores a fresh optimizer
and compares one more update on the same batch.
