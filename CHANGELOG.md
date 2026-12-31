# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/). Versions up to 1.3 were developed inside the
[mlcodec](https://github.com/sofffik/mlcodec) repository.

## [1.4.3] - 2026-12-30

### Changed

- Published on PyPI: `pip install mlcodec-replay`. Links on the PyPI page point to the files of this version.
  The code of the package is the same as in 1.4.2.

## [1.4.2] - 2026-12-24

### Fixed

- A library built with Zig, as always on Windows, used every instruction of the processor that built it. On another computer it could stop with an illegal
  instruction. Now it is built for every x86-64 processor with FMA. The files are byte for byte the same.

### Added

- Companies can evaluate Replay free for 60 days, see [COMMERCIAL.md](COMMERCIAL.md).
- Three example programs, and new pages: questions, use cases, mathematics.
- Tests on GitHub for Linux, Windows and macOS, and built packages for these systems.

## [1.4.1] - 2026-12-23

### Changed

- Going back on the GPU no longer needs video memory for a second copy of the state. If it does not fit, it goes through the GPU in slices.

### Added

- Documentation: concepts, troubleshooting, compatibility, architecture, and how to put Replay into a training loop.
- Code of conduct, template for pull requests, form for feature requests.

### Fixed

- `verify()` on the GPU did not read the checksums of single arrays in steps that the CPU wrote, and reported a damaged one as valid. The state
  itself was compared and right.
- With PyTorch before 2.5, `restore(device="cuda")` always fell back to the CPU, with a warning. Read from the sources of PyTorch, not run there.
- The documentation gave the added time of recording only in percent of a slow BF16 step on a T4, and promised too much for the checksums.
- The help of `mlcodec-replay demo --level` named the wrong version.

## [1.4.0] - 2026-12-22

### Added

- `Replay.gpu_writer()`: the GPU codes the gradient and checks the step. Only compressed data goes to the host.
- `restore()`, `verify()` and `resume()` decode and apply steps on the GPU when the optimizer is there. `restore(device=...)` chooses.
- `gpu_writer(gradient=False)` and `Replay.recompute()`: store only checksums, then train again and compare every step.
- A new gradient stream: one scale for every 256 values, common vectors of matrix rows, the factor of gradient clipping.
- `mlcodec_replay.__version__`.
- Recipes for `AdamW(fused=True)` on CUDA. If the installed PyTorch computes otherwise, steps are stored in full, with a warning.

### Changed

- The package is its own repository and works without `mlcodec`.
- New histories with `level="adaptive"` have version 3 and need Replay 1.4. Older histories can be read and continued.
- The C replay does not depend on the floating-point mode of the calling thread.
- The documentation is divided by task.

### Fixed

- Clipped and FP32 gradients were larger than with zstd in 1.3. In the measured cases they are now smaller.

## [1.3.0] - 2026-12-21

- `level="adaptive"` (`MLRSTEP2`): a separate choice of encoding for every tensor. Faster recording on the CPU.

## [1.2.0] - 2026-12-21

- Faster corrections for FP32 gradients. Background groups that commit several steps at once.

## [1.1.0] - 2026-12-21

- Training guard, Bayesian search with early stopping, retention, Replay Studio.
- Callbacks for Transformers and Lightning, export to TensorBoard, MLflow and W&B, recovery with CPU DDP.

## [1.0.0] - 2026-12-21

- `TrainingState`, `verify()`, `resume()`, `optimize()`, HTML reports, local interface and the `mlcodec-replay` command.
- The step format `MLRSTEP1` is frozen: later versions read it.

[1.4.3]: https://github.com/sofffik/mlcodec-replay/releases/tag/v1.4.3
[1.4.2]: https://github.com/sofffik/mlcodec-replay/releases/tag/v1.4.2
[1.4.1]: https://github.com/sofffik/mlcodec-replay/releases/tag/v1.4.1
[1.4.0]: https://github.com/sofffik/mlcodec-replay/releases/tag/v1.4.0
[1.3.0]: https://github.com/sofffik/mlcodec/commit/df14ad3
[1.2.0]: https://github.com/sofffik/mlcodec/commit/c1fcca2
[1.1.0]: https://github.com/sofffik/mlcodec/commit/770f179
[1.0.0]: https://github.com/sofffik/mlcodec/commit/e9e5c01
