# Prior art for Replay, repeated 2026-12-22

A search agent opened the sources and searched the extracted text by keyword. Most papers were not read line by line.
**Verdict:** correcting a recomputed optimizer step so that it is bit-exact is **published**:
[FlashFix](https://arxiv.org/abs/2612.24905) (submitted 2026-12-15) inverts the last update from its gradient and keeps
signed ULP corrections, 1 byte per parameter of fixed width, for SGD, Adam and AdamW. It undoes at most one step and
describes no durable history and no compression of gradients. The earliest dated note of Replay's correction in this
project is from 2026-11-26, so the two are independent; dates in a repository do not establish legal priority.
**Not found in what was read:** predicting forward from stored gradients, coding the correction to the real GPU state
losslessly, and keeping that for every step. That is not proof of absence. Patent coverage is poor, and US12688434
("replay logs of recent parameter updates" in a search excerpt) could not be opened: check its claims by hand before any
novelty claim.

What is published: recording gradients and replaying the optimizer (LowDiff, TierCheck, Checkmate, GoCkpt), coding the
difference in ULPs from the previous checkpoint (ULPack), and logging rounding decisions so that a replay on other hardware
matches exactly (Optimistic Verifiable Training, for layer outputs, not for the optimizer).

All numbers below are **published by the authors, not measured here**.

| Source | Setup | Cost and size | Exact? | Code |
| --- | --- | --- | --- | --- |
| [LowDiff](https://arxiv.org/pdf/2509.04084) | 4 x A100 or V100S per server, up to Qwen3-4B, every iteration | overhead 2.4-3.1 %, LowDiff+ 0.7-2.9 % (Fig. 10); storage -90.5 % against a naive differential checkpoint (Table 5) | gradients sparsified to 1 % during training; LowDiff+ replay differs by about 1e-9 (Table 4) | [GPL-3.0](https://github.com/YuchongHu/LowDiff) |
| [TierCheck](https://arxiv.org/pdf/2605.17821) | 16 x A800, 40B, every iteration | overhead 10.7-15.1 % (Fig. 6) | no: INT8 and sparse; "preclude strict bitwise exactness" | none found |
| [AdaCheck](https://www.usenix.org/system/files/fast26-liu-weijie.pdf) | FAST'26 | gradient-only saves up to 1/7 of the state (section 7) | lossless claimed, no bit test found | [Apache-2.0 branch](https://github.com/HPDL-Group/Merak) |
| [ULPack](https://arxiv.org/pdf/2610.14184) | weights only, A10 | BF16 to 0.467-0.581 of raw, FP32 to 0.710-0.792 (Table 2); encode 0.5-1.0 GB/s | yes | none found |
| [Checkmate](https://arxiv.org/pdf/2507.13522) | 12 A100 nodes, up to 4 CPU nodes, every iteration | throughput equal to no checkpoint (Fig. 6) | compared to 8 decimals | [MIT](https://github.com/hipersys-team/checkmate) |
| [GoCkpt](https://arxiv.org/pdf/2511.07035) | V100S, 8 x H100 | 0.2-1.8 % from ideal (Fig. 5) | no bit test found | none found |
| [Gemini](https://cdn.amazon.science/29/31/6523473f48e4af52252bac56ef51/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints.pdf) | 16 x p4d, 100B, every iteration | no change in iteration time (Fig. 7) | full copy | none found |
| [CheckFreq](https://www.cs.utexas.edu/~vijay/papers/fast21-checkfreq.pdf) | V100, 1080Ti | below 3.5 % | full copy | [MIT](https://github.com/msr-fiddle/CheckFreq) |

The strongest alternative is deterministic training with rare full checkpoints. NVIDIA reports about 2 % overhead for
bitwise reproducible pretraining on 2,432 GPUs, on the same hardware and software
([Megatron Core, October 2026](https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/)).
Replay needs neither deterministic kernels nor another forward and backward pass. That is the case it has to win on.

Also checked: wdCP (CF '26) stores parameter deltas with quantized residuals, probably not bit-exact (inference).
[ClearBound ARC](https://github.com/ClearBound-Labs/ARC) (AGPL-3.0, page summary only) keeps up to three full snapshots in
RAM and rolls back with half the learning rate.

## Two parts of the 1.4 gradient coder (searched 2026-12-22)

**Common vectors plus an exact residual.** The parts are known: low-rank gradients for communication (PowerSGD, Sufficient
Factor Broadcasting; lossy, or exact only for layers with a known factor form), lossless coding of gradients with a language
model (LM-GC), error-bounded gradient coding (Luo et al., IPDPS 2019). The combination, a low-rank prediction with identical
bits on every processor whose exact difference is entropy coded, was not found.

**Undoing the clipping factor.** The closest is `FloatMult` of [pcodec](https://github.com/pcodec/pcodec), which finds that
floats are integer multiples of one base, bit-exactly. It is a baseline in our benchmark (clipped gradient: 1.292 bytes
per parameter against 2.054 for zstd). Recovering a factor that multiplied bfloat16 values, as clipping does, was not found.

A failed search is not proof of novelty.

## Snapshots with recomputation, and verifiable training (read 2026-12-22)

- **SDCHunter** ([Zheng et al., OSDI '26](https://www.usenix.org/system/files/osdi26-zheng.pdf), ByteDance and SJTU; text
  searched by keyword, key passages read). Finds GPUs with silent data corruption by replaying the training from a checkpoint
  with the same data, kernels and communication order, and comparing hashes of tensors at pipeline boundaries. Production
  training runs with deterministic kernels all the time; the authors report less than 0.01 % difference in step time and less
  than 4 % overhead for SDCHunter on 50B and 150B models. It records no optimizer steps. So snapshot plus recomputation is
  in production use, and it is the main alternative to Replay where training is repeatable.
- **AFTUNE** ([arXiv 2603.07466](https://arxiv.org/html/2603.07466v2), Virginia Tech and Washington University). Records
  activations and gradients at the borders of layer blocks, and full states at the borders of step blocks (default every 8
  steps, from a summary of its appendix). Published: 17-44 % more time, 206 GB per 2,048 samples for Qwen3-14B. It says that
  a checkpoint of every step may cost much storage in long runs and rebuilds missing states by recomputation, which needs
  the same hardware and software. No lossless coding of the optimizer's path.
- **SciCheck** ([arXiv 2611.09889](https://arxiv.org/html/2611.09889v1), Gonzaga and Boise State). Commits to epoch
  checkpoints in a Merkle tree and reruns random segments of 50 steps within a measured tolerance, not bit-exactly.
  Models of 100-500 thousand parameters. Notes that keeping every checkpoint grows linearly with model size.

None of the three stores gradients of every layer and replays the optimizer from them.
