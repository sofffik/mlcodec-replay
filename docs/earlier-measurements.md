# Earlier measurements

Measurements of versions 0.1 to 1.2 on the CPU with small synthetic models. They are kept for comparison. For the current version see
[Results](results.md). [Validation of earlier versions](../checks/README.md) has more of them.

## Replay 1.0 and 1.1

These are [local measurements](policy_cpu.json) from the benchmark script
`benchmarks/replay_policy.py` on PyTorch 2.14.1 CPU, one thread. The synthetic
workload uses two linear layers, Dropout, AdamW, recorded metrics and
`TrainingState`. Model setup and post-run verification are outside the timer.
Every mode verified all states and produced the same optimizer digest sequence.
The installed baseline was Replay 1.0.0. Here “adaptive” refers to the
1.1 storage flag `adaptive=True`. Every run used v1 steps.

| Model width and steps | Repeats | 1.0 median | 1.1 default | 1.1 adaptive | Adaptive, groups of 8 | 1.0 bytes | Adaptive bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128, 32 | 7 | 247.9 ms | 259.8 ms | 256.9 ms | 209.9 ms | 4,351,867 | 4,068,524 |
| 512, 16 | 5 | 783.4 ms | 643.9 ms | 602.0 ms | 588.7 ms | 30,953,065 | 30,857,933 |

Individual timings vary substantially. The smaller workload was slower
with either per-step 1.1 mode. Grouping changes durability. Compare the
settings on your own storage before choosing a commit policy.

## Replay 0.1.0

One Linux x86-64 CPU run with PyTorch 2.5.1, NumPy 2.3.5 and 8,392,704 parameters
produced the following averages in bytes per parameter per step. Both runs matched
bit for bit across 32 updates and the next update after recovery.

| Forward pass | Replay file | Compressed differences | Raw FP32 weights and moments |
| --- | ---: | ---: | ---: |
| FP32 | 3.3692 | 8.3456 | 12 |
| BF16 autocast | 1.3539 | 8.3455 | 12 |

Replay includes the step header. The baseline sums three MLCodec difference streams
per tensor, using zero moments before the first step. Both exclude the initial base.
These synthetic two-layer runs exclude the history index, additional training
state and periodic checkpoints. Earlier A100 and T4 measurements used sampled
optimizer states. Measure storage for the entire history directory and
end-to-end training throughput on your own workload.

---

Previous: [Results](results.md) · [All pages](README.md) · Next: [Related work](related-work.md)
