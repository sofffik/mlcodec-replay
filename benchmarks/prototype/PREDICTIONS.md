# Predictions for the Replay GPU comparison (written 2026-12-22, before any run)

Setup: Pythia-160m (162 M parameters) continued on WikiText-2, 8 x 512 tokens, fused AdamW, FP32 weights,
BF16 autocast, one L4 on Colab. "B/p" = bytes per parameter per step. Raw AdamW state is 12 B/p.

| # | Question | Expected |
| --- | --- | --- |
| P1 | Step file, BF16 autocast, no clipping | 1.10-1.20 B/p, correction < 0.001 |
| P2 | Same with gradient clipping that is active | 2.5-3.3 B/p (the scale factor fills the low mantissa bits) |
| P3 | Same with 4 accumulated micro-batches | 1.5-2.5 B/p |
| P4 | FP32 forward, no autocast | 2.8-3.3 B/p |
| P5 | XOR with the previous state + zstd | 8-9.5 B/p; plain mlcodec delta 6-7 B/p |
| P6 | nvCOMP on the BF16 gradient, bytes split | 1.2-1.5 B/p at > 5 GB/s |
| P7 | Synchronous record() | 3-6 s added to a step of 0.2-0.4 s, i.e. > 1000 % |
| P8 | async_writer() | trainer still blocked > 1 s per step, throughput set by the CPU writer |
| P9 | torch.save every step | 1.5-4 s added; asynchronous save about 0.5 s blocked while the writer keeps up |
| P10 | Recomputing one step on the same GPU after a full checkpoint | bit-exact and faster than decoding one Replay step |
| P11 | Saving the gradient only and re-running torch's own optimizer on the GPU | bit-exact, same bytes as Replay |
| P12 | Resume in a new process after kill -9 | exact at the last committed step, next steps equal to the uninterrupted run |

Decision rule for a GPU encoder: prototype it if (P7 or P8) blocks the trainer by more than 10 % of a step and
the parts a GPU could take over (snapshot copies, comparison, checksum, encoding) are more than 80 % of that time.

## GPU encoder (written after its bit-exact test on the laptop, before any run on the L4)

The rule above was met by the stored T4 runs of 2026-12-21 (120-150 ms per call against 0.43 ms for a plain step) and by
the laptop smoke run. Prototype: `research/replay-gpu`. Laptop test, 1.5 M parameters: 1.39 B/p, against 1.31 for the CPU codec.

| # | Question | Expected on the L4, Pythia-160m |
| --- | --- | --- |
| P13 | Bytes, BF16 autocast | 1.15-1.30 B/p, 5-10 % more than the CPU codec |
| P14 | Bytes with active clipping | the same as without clipping, since the scale factor is kept apart |
| P15 | Trainer blocked per step, files in RAM | 40-100 ms, i.e. 10-30 % of a step |
| P16 | Same on the Colab disk | limited by the disk if it writes less than about 0.6 GB/s |
| P17 | Extra VRAM | below 2 B/p (0.3 GB) |
| P18 | Restore, per step | GPU reader 50-150 ms, faster than recomputing a step; C reader 0.5-1.5 s |
