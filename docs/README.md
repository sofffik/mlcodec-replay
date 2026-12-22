# Documentation

New here? Read [Getting started](getting-started.md), then [Recording](recording.md).

## Guides

| Page | What you learn |
| --- | --- |
| [Getting started](getting-started.md) | Install, record a first history, the words used in these pages |
| [Recording](recording.md) | Direct, in the background, from the GPU, and without gradients |
| [Restoring, comparing and branching](restoring.md) | Go to any step, compare steps, continue on a branch |
| [Resuming](resuming.md) | Continue after a crash with the same data order and random numbers |
| [Dashboard](dashboard.md) | See a history in the browser |
| [Command line](command-line.md) | Check, export and shrink histories from a terminal |
| [Training guard](guard.md) | Catch a bad step and retry it automatically |
| [Settings search](search.md) | Try optimizer settings from a saved step |
| [Integrations](integrations.md) | Transformers, Lightning, TensorBoard, MLflow, W&B, Jupyter |
| [Distributed training](distributed.md) | Several CPU workers with DDP |

## Reference

| Page | Contents |
| --- | --- |
| [API](api.md) | Every public class and function |
| [Storage](storage.md) | Compression levels, full copies, groups, format versions |
| [Retention](retention.md) | Limit the size of a history |
| [Step files](step-files.md) | Work with single files and NumPy |

## Background

| Page | Contents |
| --- | --- |
| [Results](results.md) | Measurements of the current version, with losses and limits |
| [Expectations](../benchmarks/PREDICTIONS.md) | What was expected before each measurement |
| [Earlier measurements](earlier-measurements.md) | Versions 0.1 to 1.2 |
| [Validation of earlier versions](../checks/README.md) | Checks of 1.1 to 1.3 on the CPU |
| [Related work](related-work.md) | What others have published |

[A local notebook](../examples/Replay_Local.ipynb), in Russian, shows a bad update, its retry and a search.
