# Results

Measured on 2026-12-22 and 2026-12-23.

## Summary

| Question | Answer |
| --- | --- |
| Are restored steps exact? | Yes, all of them, bit for bit |
| Size of a step | 0.92 bytes per parameter with BF16 training, 2.44 with FP32. A full copy has 12 |
| Against zstd on the same gradients | 5-11 % smaller, 55 % with gradient clipping |
| Added time, recording from the GPU | On a T4 60-90 ms for a BF16 step and 40-100 ms for an FP32 step. That is about 5 % and 4-10 % there. A T4 has slow BF16 steps, so the BF16 percentage does not carry over to newer cards |
| Going back | Loading a full state, about 3 s, and then 0.13 s per step on the GPU or 0.79 s on the CPU. Training a step again takes 1.47 s |
| Where it loses | Coding on the CPU is 4-6 times slower than zstd-1 |
| When something else is better | If training repeats exactly, snapshots with recomputation are cheaper, see [section 7](#7-full-cost-against-snapshots-with-recomputation) |

## Setup

One Colab T4 (15 GB, driver 580.82, 8 CPU threads, 50 GB RAM), PyTorch 2.14.1. Pythia-160m, 162.3 M parameters, trained on
WikiText-2 with 8 x 512 tokens, `AdamW(fused=True)`, FP32 weights, BF16 autocast. The state (weights and two moments) is
1.95 GB, 12 bytes per parameter. Files go to a RAM disk unless stated otherwise. One GPU type, one model and one data set:
other models and cards will give other numbers.

Raw records, scripts and expectations: [sections 1, 2 and 4](../benchmarks/prototype), [sections 5 and 6](../benchmarks/results). The scripts of the first group
belong to version 1.3 inside mlcodec and do not run here. Expected results were written before each run, section 5 compares them.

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

Numbers published by the authors are in [Related work](related-work.md); none of them was measured here.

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

## 4. Before 1.4: going back on the CPU

| | Time | Exact |
| --- | ---: | --- |
| Decode and replay one step on the CPU | 0.95-0.99 s | yes |
| First step after a full state | 7.9 s | yes |
| Recompute one step on the same GPU type | 1.46 s | 8 of 8 steps, also in a new process |
| Resume after the process was killed in step 28 | 53.5 s | resumed at 27, state and next step exact |

PyTorch gave repeatable results here without any deterministic mode. That is a fact about this model, card and version, not a guarantee.

## 5. The coder and the GPU writer of 1.4

Same card and model, [raw log](../benchmarks/results/recording_t4_d846e6c.log) of commit 5a6cd08, which was d846e6c before publication. All restored steps
were exact. The gradients are not those of section 2, so the last digits differ.

Bytes per parameter for the gradients alone:

| | BF16 | clipped | 4 batches added | FP32 |
| --- | ---: | ---: | ---: | ---: |
| Replay 1.4 | 0.920 | 0.920 | 1.434 | 2.436 |
| zstd-1 on byte planes | 1.032 | 2.054 | 1.547 | 2.554 |
| pcodec, the better of two modes | 1.101 | 1.292 | 1.731 | 2.622 |
| Smaller than zstd-1 by | 10.8 % | 55.2 % | 7.3 % | 4.6 % |
| Smaller than the best other method by | 10.8 % | 28.8 % | 7.3 % | 4.6 % |

Stronger and slower levels of zstd, such as 19, have not been measured, so the advantage over zstd in general may be smaller. pcodec finds the clipping factor too, which zstd cannot. It took 5-13 s per step on the CPU. Only the bias vectors and the weights of the
normalization layers, a tiny part of the model, are still smaller with zstd.

Added time of `gpu_writer()`, against plain training in the same process. Each number is a block of 10 steps. The second run
([raw log](../benchmarks/results/recording_t4_47fc3ea.log), commit 47fc3ea) has a new kernel that writes the bits, and compares each
block with the mean of plain training before and after it. The third run ([raw log](../benchmarks/results/recording_t4_9d0ce21.log), commit 9d0ce21) has the same
kernels and more settings.

| Training | Files | First run | Second run | Third run | With the new kernel, ms per step |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | RAM disk | 11.4, 12.4, 2.9 % | 4.6, 5.9 % | - | 63, 84 |
| BF16 | disk | 11.2, 2.9, 3.9 % | 6.0 % | - | 86 |
| FP32 | RAM disk | 18.4, 12.3 % | 10.2 % | 9.1, 3.7 % | 103, 94, 38 |
| BF16, clipped | RAM disk | 3.6, 7.2 % | - | 2.6 % | 39 |
| 4 batches added | RAM disk | 6.7 % | - | 2.8 % | 161 |
| BF16, steps without gradient | RAM disk | - | 1.4, -1.4 % | - | 21, -20 |
| No recording, for comparison | - | 2.1, -2.3, 1.0 % | - | - | - |
| BF16, background writer on the CPU | RAM disk | 279 % | - | - | - |

**The noise is as large as the effect.** Plain blocks before and after the same recorded block differ by up to 5.8 %. Against the plain block after it, a
recorded BF16 block of the second run took 2.1-4.8 % longer, against the one before it 7.2-7.5 %. Recording was slower than both neighbours in every block of the second and third run with
gradients, so it does cost time, but the last digits of these numbers mean nothing.

**A T4 has no BF16 cores.** Its plain BF16 step takes 1.3-1.5 s, longer than an FP32 step with 1.0 s. A card with BF16 cores should train several times faster, and
recording will probably not become faster at the same rate. This has not been measured yet. So look at the milliseconds, not at the percentage.

Extra video memory was 2.6 MB. Time of the
parts on the GPU:

| Part | BF16, first run | BF16, second run | FP32, first run | FP32, second run |
| --- | ---: | ---: | ---: | ---: |
| Look at the gradient | 27.6 ms | 24.7 ms | 29.4 ms | 29.3 ms |
| Write the bits | 50.4 ms | 8.8 ms | 110 ms | 12.4 ms |
| Checksums | 7.2 ms | 7.2 ms | 7.2 ms | 7.2 ms |

**Coding on the CPU is slower than zstd.** One step took 4.2-4.9 s in the first run and 3.5-4.0 s in the second, zstd-1 0.75-0.94 s in the first.
More than half of the time in the first run went into the choice of common vectors. This concerns `record()` and `async_writer()`. `gpu_writer()` uses
this path only for the first update of a parameter and for a PyTorch version it does not know.

Going back, files on a RAM disk, all states exact:

| | GPU | CPU |
| --- | ---: | ---: |
| One more step | 0.13 s | 0.79 s |
| 6 steps, with loading the full state | 3.7 s | 6.3 s |
| 24 steps, with loading the full state | 6.1 s | 20.6 s |
| Extra video memory | 2.1 GB | 0 |

With less video memory, the state goes through the GPU in slices. Third run, 24 steps back with loading the full state, all exact:

| Slices | Time | Extra video memory |
| --- | ---: | ---: |
| 1 | 6.5 s | 2.11 GB |
| 2 | 6.0 s | 1.07 GB |
| 4 | 6.0 s | 0.54 GB |
| 8 | 6.1 s | 0.27 GB |
| As many as needed with 0.75 GB free | 6.4 s | - |
| As many as needed with 0.05 GB free | 6.1 s | - |
| On the CPU | 21.6 s | 0 |

Training one step again took 1.47 s. `recompute()` over 24 steps without gradient took 35.5 s and was exact. Such a step takes 49 KB.

### Against what was expected

[Expectations](../benchmarks/PREDICTIONS.md) were written before the runs.

| | Expected | Measured | |
| --- | ---: | ---: | --- |
| BF16 gradient, bytes per parameter | 0.86-0.90 | 0.92 | worse |
| 4 batches added, FP32, bytes per parameter | 1.45-1.52, 2.38-2.43 | 1.43, 2.44 | better, slightly worse |
| Smaller than zstd-1 for every group of matrices | yes | yes | as expected |
| Noise between plain blocks | within 1.5 % | up to 2.3 % | worse |
| Added time, BF16, first run | 4-8 % | 2.9-12.4 % | worse |
| Added time, BF16, disk against RAM disk, first run | 1-3 points more | not more | no difference seen |
| Three kernels together, BF16, first run | 25-50 ms | 85 ms | wrong |
| Extra video memory | below 300 MB | 2.6 MB | better |
| Write the bits, BF16 and FP32, new kernel | 8-16, 12-25 ms | 8.8, 12.4 ms | as expected |
| Added time, BF16 | 4-7 % | 4.6-6.0 % | as expected |
| Added time, FP32, second run | 6-10 % | 10.2 % | slightly worse |
| Added time, FP32, two blocks of the third run | 8-12 % | 9.1, 3.7 % | one as expected, one better |
| Added time with clipping, with 4 batches added | 4-7 %, 2-4 % | 2.6 %, 2.8 % | better, as expected |
| Extra video memory with 4 slices | 25-35 % of one slice | 26 % | as expected |
| 24 steps back in 1, 2, 4, 8 slices | 6, 6.5, 7, 8 s | 6.5, 6.0, 6.0, 6.1 s | better: slices cost nothing here |
| With 0.05 GB free | the CPU does it | the GPU did it | better |
| Added time, steps without gradient | below 2 % | 0 % within the noise | as expected |
| One more step back on the GPU | 0.10-0.20 s | 0.13 s | as expected |
| Mean return with a full state every 100 steps | 10-16 s | 9.5 s | slightly better |
| Coding on the CPU against zstd-1, first run | 0.7-1.3 times | 4.7-5.8 times | wrong |
| Coding on the CPU, BF16, second run | 1.2-2.0 s | 3.5 s | wrong |
| Another attention kernel gives other bits | yes | no, the same bits | wrong |
| The batch in two parts, another token, the CPU give other bits | yes | yes | as expected |
| Snapshots win in size, added time and return at once | K from 12 to 70 | K of 11 or 12 | right for the CPU return of 1.3 only |

## 6. Can the step be computed again instead?

For the same model, 8 of 8 steps gave the same bits when they were computed again, and so they did with another attention
kernel. They did not with the batch split in two parts, with one token changed, or on the CPU (0 of 148 gradients equal).
A Replay history returned without the GPU, the model code and the data.

## 7. Full cost against snapshots with recomputation

Pythia-160m, BF16, recording and return on the GPU. Return is the mean time to reach a random step, calculated from the measured parts by
[full_cost.py](../benchmarks/full_cost.py).

| Way | MB per step | GB per 1000 steps | Added time | Mean return |
| --- | ---: | ---: | ---: | ---: |
| Replay, full state every 100 steps | 170 | 170 | 7.0 % (partly estimated) | 9.5 s |
| Snapshot every 10 steps, recompute | 195 | 195 | 3.1 % | 7.9 s |
| Snapshot every 20 steps, recompute | 97 | 97 | 1.6 % | 15.3 s |
| Snapshot every 100 steps, recompute | 19 | 19 | 0.3 % | 74.1 s |
| XOR delta of every step (times estimated) | 1138 | 1138 | 13.4 % | 6.7 s |

The added time of Replay is the measured 5.3 % for a step plus an estimate for the full state, which it writes while training waits: the 2.35 s of
`torch.save` in section 1, divided by 100. The snapshots are counted with a background copy.

**If training repeats exactly, snapshots are the better choice.** With a snapshot every 11 or 12 steps they need as many bytes as Replay, return
as fast and slow the training less. Rarer snapshots take less space but return more slowly: from one every 13 steps on, Replay returns faster.
Without a GPU for the return, that point is at one every 56 steps.

Snapshots need the data, the code, the same type of GPU and repeatable kernels. Replay needs none of them, see section 6.

---

Previous: [Step files](step-files.md) · [All pages](README.md) · Next: [Earlier measurements](earlier-measurements.md)
