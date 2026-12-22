# Measurements of 2026-12-22

One Colab T4 (15 GB, driver 580.82, 8 CPU threads, 50 GB RAM), PyTorch 2.14.1. Pythia-160m, 162.3 M parameters, trained on
WikiText-2 with 8 x 512 tokens, `AdamW(fused=True)`, FP32 weights, BF16 autocast. The state (weights and two moments) is
1.95 GB, 12 bytes per parameter. Files go to a RAM disk unless stated otherwise. One GPU type, one model and one data set:
other models and cards will give other numbers.

Raw records and scripts of sections 1-4: `benchmarks/gpu` on the branch `feature/standalone-replay` of the mlcodec repository.
Expected results were written before each run; the last section compares them.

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

Numbers published by the authors are in [Prior art](PRIOR_ART.md); none of them was measured here.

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
