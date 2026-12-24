# Documentation

| You want to | Read |
| --- | --- |
| Try it | [Getting started](getting-started.md) |
| Put it into your training loop | [In your training loop](recording.md#in-your-training-loop), then [Resuming](resuming.md) |
| Know whether it fits your model | [Compatibility](compatibility.md) and [when to use it, and when not](../README.md#when-to-use-it-and-when-not) |
| Understand an error message | [Troubleshooting](troubleshooting.md) |
| Run a complete program | [Examples](../examples/README.md) |
| Change the code | [Contributing](../CONTRIBUTING.md) and [Architecture](architecture.md) |

## Guides

| Page | What you learn |
| --- | --- |
| [Getting started](getting-started.md) | Install, record a first history, go back |
| [Concepts](concepts.md) | What a history contains, how going back works, branches, glossary |
| [Recording](recording.md) | Where it goes in a training loop. Direct, in the background, from the GPU, and without gradients |
| [Restoring, comparing and branching](restoring.md) | Go to any step, compare steps, continue on a branch |
| [Resuming](resuming.md) | Continue after a crash with the same data order and random numbers |
| [Dashboard](dashboard.md) | See a history in the browser |
| [Command line](command-line.md) | Check, export and shrink histories from a terminal |
| [Training guard](guard.md) | Catch a bad step and retry it automatically |
| [Settings search](search.md) | Try optimizer settings from a saved step |
| [Integrations](integrations.md) | Transformers, Lightning, TensorBoard, MLflow, W&B, Jupyter |
| [Distributed training](distributed.md) | Several CPU workers with DDP |
| [Troubleshooting](troubleshooting.md) | Error messages, their causes and what to do |
| [Questions](faq.md) | Short answers: choosing a tool, optimizers, disk space, safety, licence |
| [Use cases](use-cases.md) | What was tried on real models, what should work, what Replay is wrong for |

## Reference

| Page | Contents |
| --- | --- |
| [API](api.md) | Every public class and function |
| [Compatibility](compatibility.md) | Optimizers, systems and versions, and what was tested |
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
| [Mathematics](mathematics.md) | Why the bits are the same, the checksum, the gradient stream, the cost of going back |
| [Architecture](architecture.md) | For contributors: modules, the way of a step, how to add an optimizer |

[A local notebook](../examples/Replay_Local.ipynb), in Russian, shows a bad update, its retry and a search.
