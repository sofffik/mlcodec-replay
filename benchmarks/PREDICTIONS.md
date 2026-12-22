# Expected results of the 1.4 GPU recorder, written before its first run on the T4

Setup: Colab T4 (2 CPU threads; the machine reports 8, corrected afterwards), Pythia-160m, 162.3 M parameters, WikiText-2, 8 x 512 tokens, AdamW(fused=True). A plain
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
