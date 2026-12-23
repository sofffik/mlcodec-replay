# Expected results of the 1.4 GPU recorder, written before its first run on the T4

Setup: Colab T4 (8 CPU threads; this line said 2 before the run), Pythia-160m, 162.3 M parameters, WikiText-2, 8 x 512 tokens, AdamW(fused=True). A plain
step took about 1.42 s there. The prototype of the preceding version added 328 ms (23 %) with files in RAM and 378 ms (27 %)
on the disk, with noise of about 6 % between processes. `recording.py` alternates plain and recorded blocks in one process.

| # | Question | Expected |
| --- | --- | --- |
| R1 | Noise: plain blocks against plain blocks | within 1.5 % |
| R2 | Added time, BF16, files in RAM | 60-110 ms, 4-8 %; the goal is at most 10 % |
| R3 | The same on the Colab disk | 1-3 points more |
| R4 | Three kernels together | 25-50 ms, of it the bit writer about half |
| R5 | Bytes per parameter: BF16, clipped, 4 batches added, FP32 | 0.93-0.97, the same, 1.50-1.58, 2.42-2.50 |
| R6 | Extra video memory at the peak of a step | below 0.3 GB (BF16) |
| R7 | Every restored step | bit-exact, no full snapshot needed |

If R2 fails, the profile must show which part is responsible.

## Full cost, and what recomputation cannot give (written 2026-12-22, before the run)

| # | Question | Expected |
| --- | --- | --- |
| C1 | Snapshots every K steps with recomputation against Replay, one T4, repeatable training | snapshots win in bytes, added time and mean return time for every K from about 12 to 70 |
| C2 | Recomputation as it was, same GPU | bit-exact |
| C3 | Batch split in two; another attention kernel; one token changed; on the CPU | not exact, each of them |
| C4 | Restoring from the history without GPU, model code and data | bit-exact, about 1 s per step |

## A scale for every 256 values (written 2026-12-22, before its first run on full gradients)

Seen on strided samples of an A100 run only: 0.924 against 1.008 bytes per parameter for zstd (BF16). In the samples a row has 48
values, so a scale covers about five rows; in full matrices it covers a part of one row.

| # | Question | Expected |
| --- | --- | --- |
| S1 | Full T4 gradients, bytes per parameter: BF16, clipped, 4 batches added, FP32 | 0.86-0.90, the same, 1.45-1.52, 2.38-2.43 |
| S2 | Smaller than zstd-1 on byte planes in total | yes, for all four kinds |
| S3 | Smaller than zstd-1 for every group of matrices | yes, except tensors below 4,096 values |
| S4 | CPU encoding time against zstd-1 with all threads | about equal, 0.7-1.3 times |

## Going back on the GPU (written 2026-12-22, before the code)

Until now a CPU applied the recorded steps: 0.95 s each on the T4 machine, against 1.46 s to train the step again. The recording
kernel already computes the same update on the GPU. New: one kernel that reads a coded gradient and applies the step.

| # | Question | Expected |
| --- | --- | --- |
| G1 | The kernel alone: laptop RTX 4050, 32.8 M parameters; T4, 162.3 M | 3-6 ms; 40-80 ms |
| G2 | One more step back on the T4 machine, files in RAM | 0.10-0.20 s: 5-9 times faster than the CPU, 7-14 times faster than training it again |
| G3 | The state after every step | bit-exact, checked by the recorded checksums |
| G4 | Mean return time with a full state every 100 steps | 10-16 s instead of 56 s |
| G5 | Against snapshots with recomputation, repeatable training | return time equal at K of about 10-20 instead of 76; bytes unchanged |

## Second T4 run (written 2026-12-22, before it)

The first run showed the bit writer at 50 ms (BF16) and 110 ms (FP32) on the T4, with 1.2 ms per 33 M parameters on a laptop GPU: every thread
wrote to a place of its own, too much for a 4 MB cache. It now collects a chunk in shared memory. CPU coding was slow because every
coding thread started BLAS threads.

| # | Question | Expected |
| --- | --- | --- |
| T1 | Bit writer, BF16 and FP32 | 8-16 ms and 12-25 ms |
| T2 | Added time, files in RAM, BF16 and FP32, between two plain blocks | 4-7 % and 6-10 % |
| T3 | Steps without gradient | below 2 % |
| T4 | CPU coding of all BF16 gradients (it was 4.4 s, zstd-1 0.75 s) | 1.2-2.0 s with the replay of the step included |

## Going back in slices (written 2026-12-23, before the first run)

Restoring on the GPU needed room for the whole state, 13 bytes per parameter. Without it the CPU applied the steps, about six times slower. Now
the state is cut into slices that fit. Each one goes through all steps and reads only its own part of the files.

| # | Question | Expected |
| --- | --- | --- |
| P1 | Restored states with 2, 4 and 8 slices | bit-exact, and the same reports about damaged files |
| P2 | Extra video memory with 4 slices | 25-35 % of that for the whole state |
| P3 | Time of one more step with 4 slices, files in RAM | 1.1-1.5 times that of one slice; more only from headers read again |
| P4 | One slice, compared with version 1.4.0 | no slower than the noise |

Added on the same day, after 24 small steps on a laptop card (2, 4 and 8 slices exact, 26 % of the memory with 4) and before the third run on the T4:

| # | Question | Expected |
| --- | --- | --- |
| P5 | T4, 24 steps back: 1, 2, 4 and 8 slices | 6, 6.5, 7, 8 s; the CPU needed 20.6 s |
| P6 | T4 with 0.75 GB free | 4 or 5 slices, exact, no warning |
| P7 | T4 with 0.05 GB free | the CPU does it, with a warning, exact |
| P8 | Added time, two blocks of FP32 | 8-12 % |
| P9 | Added time with clipping and with 4 added batches, bit writer of 1.4 | 4-7 % and 2-4 % |

## A card with BF16 cores (written 2026-12-23, before the first run on an L4)

A review pointed out that a T4 has no BF16 cores: its BF16 steps are slower than its FP32 steps, so the added time in percent looks small. The cost in
milliseconds depends mostly on the memory of the card, and that of an L4 is not faster.

| # | Question | Expected |
| --- | --- | --- |
| L1 | A plain BF16 step on the L4 | 250-400 ms, on the T4 it was 1.3-1.5 s |
| L2 | Added by recording, BF16, three blocks | 40-80 ms, so 12-25 %: more than the goal of 10 % |
| L3 | Added by recording, FP32, three blocks | 50-100 ms, 10-20 % |
| L4 | Gradients against zstd-19 on byte planes instead of zstd-1 | Replay still smaller: BF16 by 7-10 %, FP32 by 2-4 % |

Not run yet: Colab gave no L4 on 2026-12-23. These four stay open.

The outcome of the others is in [Results](../docs/results.md#against-what-was-expected), the wrong expectations included.
