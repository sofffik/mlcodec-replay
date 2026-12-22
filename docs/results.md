# Results

Measured on 2026-12-22.

## Summary

| Question | Answer |
| --- | --- |
| Are restored steps exact? | Yes, all of them, bit for bit |
| Size of a step | 0.92 bytes per parameter with BF16 training, 2.44 with FP32. A full copy has 12 |
| Against zstd on the same gradients | 5-11 % smaller, 55 % with gradient clipping |
| Added time, recording from the GPU | 3-12 % with BF16, 12-18 % with FP32. The goal was at most 10 % |
| One step back | 38 ms on a laptop GPU, 272 ms on its CPU (33 M parameters) |
| When something else is better | If training repeats exactly, snapshots with recomputation are cheaper, see [section 7](#7-full-cost-against-snapshots-with-recomputation) |

## Setup

One Colab T4 (15 GB, driver 580.82, 8 CPU threads, 50 GB RAM), PyTorch 2.14.1. Pythia-160m, 162.3 M parameters, trained on
WikiText-2 with 8 x 512 tokens, `AdamW(fused=True)`, FP32 weights, BF16 autocast. The state (weights and two moments) is
1.95 GB, 12 bytes per parameter. Files go to a RAM disk unless stated otherwise. One GPU type, one model and one data set:
other models and cards will give other numbers.

Raw records and scripts of sections 1-4: `benchmarks/gpu` on the branch `feature/standalone-replay` of the mlcodec repository.
Expected results were written before each run; section 5 compares them.

## 1. Before 1.4: what version 1.3 cost on this card

| Way of keeping every step | Bytes per parameter and step | Step time, ms | Added |
| --- | ---: | ---: | ---: |
| Plain training (two runs) | - | 1416, 1501 | - |
| Replay 1.3, `record()` | 1.114 | 10079 | +8663 |
| Replay 1.3, background writer | 1.114 | 7250 | +5834 |
| `torch.save` | 12.0 | 3767 | +2352 |
| Copy to the host, save in a thread | 12.0 | 1862 | +446 |
| `torch.distributed.checkpoint` async | 12.0 | 3753 | +2338 |
| GPU prototype (the basis of 1.4) | 1.15 | 1744 | +328 |

So 1.3 was 10 times smaller than full saves and far slower than all of them. The two plain runs differ by 6 %, so differences
of less than about 100 ms in this table mean nothing. On the Colab disk a full save every step adds 5.0-6.7 s, because the
disk cannot take 1.95 GB per step; the prototype cost +378 ms there.

Only the last full save was kept in these runs. A history of full saves needs 1.95 GB for each step.

## 2. General compressors on the same steps

Bytes per parameter. "XOR" is the whole state against the preceding one; it needs no knowledge of the optimizer. "Gradient" is
the gradient only; it needs a deterministic replay of the optimizer such as the one in this package.

| Method | BF16 | clipped | 4 batches added | FP32 |
| --- | ---: | ---: | ---: | ---: |
| XOR + zstd-1 | 6.53 | 6.02 | 6.76 | 6.55 |
| XOR + nvCOMP ANS (GPU, 0.10 s) | 6.89 | 6.35 | 7.15 | 6.92 |
| mlcodec delta | 6.14 | 5.44 | 6.30 | 6.17 |
| Gradient + nvCOMP ANS (GPU, 0.07-0.08 s) | 1.25 | 2.26 | 1.77 | 2.77 |
| Gradient + nvCOMP Zstd (GPU, 0.4-0.9 s) | 1.08 | 2.11 | 1.61 | 2.59 |
| Gradient + zstd-1 (CPU) | 1.03 | 2.05 | 1.53 | 2.55 |
| Gradient, Replay 1.3 | 1.11 | 1.78 | 1.62 | 2.64 |

**The gradient coder of 1.3 lost to plain zstd on byte planes** in three of four cases. Most of the gain over full
checkpoints came from replaying the optimizer, not from the coder. Section 5 has the coder of 1.4.

### Published systems

Numbers published by the authors are in [Prior art](related-work.md); none of them was measured here.

- **LowDiff** (code read, not run). It keeps the largest 1 % of each gradient and trains with that reduced gradient. Its code
  stores a 4-byte value and an 8-byte index for each, so about 0.12 bytes per parameter for each worker: about 8 times
  smaller than Replay, but the training itself is changed. A comparison of sizes alone would be unfair to both.
- **LowDiff+, the form that keeps dense gradients.** Its principle was measured here without its code: copy the gradient to
  the host, code it on the CPU, and run PyTorch's own optimizer on the GPU to go back. 1.11 bytes per parameter, +857 ms per step,
  0.77 s per step on the way back, bit-exact here. Unlike Replay it needs the same optimizer code and GPU type for exactness, and it does
  not check the result.
- **Checkmate** (code listing read, not run) sends gradients over the network to separate CPU machines. It needs several nodes.
- **AdaCheck** has public code for multi-GPU training with Merak, not run. **TierCheck** and **ULPack**: no code found.

## 3. Why earlier documents give both 1.1 and 3.3 bytes per parameter

The size depends on how many mantissa bits of the gradient are really used, not on the version of Replay:

- 1.08-1.16: BF16 autocast. Most gradient values have 8 significant bits, so 16 of 32 bits are zero.
- 1.6: several micro-batches added. The sums use more bits.
- 2.6: FP32 forward and backward pass on the real model.
- 3.309: a synthetic dense FP32 gradient of random numbers on the CPU. Nothing repeats, so this is close to the worst case.

All of them are bytes per parameter **and step**. A quoted "1.1" holds for BF16 autocast only.

## 4. Going back

| | Time | Exact |
| --- | ---: | --- |
| Decode and replay one step on the CPU | 0.95-0.99 s | yes |
| First step after a full state | 7.9 s | yes |
| Recompute one step on the same GPU type | 1.46 s | 8 of 8 steps, also in a new process |
| Resume after the process was killed in step 28 | 53.5 s | resumed at 27, state and next step exact |

PyTorch gave repeatable results here without any deterministic mode. That is a fact about this model, card and version, not a guarantee.

## 5. The coder and the GPU writer of 1.4

Same card and model, commit d846e6c, [raw log](../benchmarks/results/recording_t4_d846e6c.log). All restored steps were exact.

Bytes per parameter for the gradients alone:

| | BF16 | clipped | 4 batches added | FP32 |
| --- | ---: | ---: | ---: | ---: |
| Replay 1.4 | 0.920 | 0.920 | 1.434 | 2.436 |
| zstd-1 on byte planes | 1.032 | 2.054 | 1.547 | 2.554 |
| Smaller by | 10.8 % | 55.2 % | 7.3 % | 4.6 % |

Only the bias vectors, a tiny part of the model, are still smaller with zstd.

Added time of `gpu_writer()`, against plain training in the same process:

| Training | Files | Added, each block of 10 steps |
| --- | --- | ---: |
| BF16 | RAM disk | 11.4, 12.4, 2.9 % |
| BF16 | disk | 11.2, 2.9, 3.9 % |
| BF16, clipped | RAM disk | 3.6, 7.2 % |
| 4 batches added | RAM disk | 6.7 % |
| FP32 | RAM disk | 18.4, 12.3 % |
| No recording, for comparison | - | 2.1, -2.3, 1.0 % |
| BF16, background writer on the CPU | RAM disk | 279 % |

**The goal of at most 10 % was not met for FP32 and only partly for BF16.** The kernel that writes the bits took 50 ms (BF16) and
110 ms (FP32). It has been rewritten since. On a laptop GPU it takes 1.2 ms instead of 2.0 ms for 33 M values. The new kernel has
not been measured on a T4 yet.

**Coding on the CPU was slower than zstd**: 4.2-4.9 s against 0.75-0.94 s for one step. The cause, threads of the matrix library
fighting with those of the coder, is removed. On a laptop with 81 M synthetic values the time fell from 0.82 to 0.36 s, zstd-1 took
0.33 s. This is not measured on the T4 yet either.

Going back on the GPU, on an RTX 4050 laptop with 33 M parameters: 38 ms for one step, 272 ms on the CPU, exact in both cases.

### Against what was expected

[Expectations](../benchmarks/PREDICTIONS.md) were written before the runs. Right: the gain over zstd in all cases, exactness. Wrong: BF16 sizes
(0.92, expected 0.86-0.90), CPU coding time (about 6 times that of zstd, expected about the same), the time of the GPU kernels
(about twice as long).

## 6. Can the step be computed again instead?

For the same model, 8 of 8 steps gave the same bits when they were computed again, and so they did with another attention
kernel. They did not with the batch split in two parts, with one token changed, or on the CPU (0 of 148 gradients equal).
A Replay history returned without the GPU, the model code and the data.

## 7. Full cost against snapshots with recomputation

Pythia-160m, BF16. Replay is counted with the measured prototype of 1.4 and the return on the CPU, so the new return on the GPU
is not in this table. Return is the mean time to reach a random step.

| Way | MB per step | GB per 1000 steps | Added time | Return |
| --- | ---: | ---: | ---: | ---: |
| Replay, full state every 100 steps | 170 | 170 | 25 % | 56 s |
| Snapshot every 10 steps, recompute | 195 | 195 | 3 % | 8 s |
| Snapshot every 20 steps, recompute | 97 | 97 | 1.6 % | 15 s |
| Snapshot every 100 steps, recompute | 19 | 19 | 0.3 % | 74 s |
| XOR delta of every step | 1138 | 1138 | about 13 % | 7 s |

**If training repeats exactly, snapshots win.** At a snapshot every 11 steps they take as many bytes as Replay and return faster. Replay is for
steps that cannot be computed again, see section 6.
