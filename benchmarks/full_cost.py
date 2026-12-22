"""Full cost of being able to return to any step: Replay, snapshots every K steps with recomputation, a delta every step.

    python full_cost.py [--replay-bpp B --replay-ms MS --step-ms MS --decode-s S ...]

Pure arithmetic on measured numbers. The defaults are T4 measurements: Pythia-160m, 8 x 512 tokens, for Replay
the run of commit 47fc3ea with recording and return on the GPU. The delta is XOR with
the preceding state on the GPU and nvCOMP ANS (6.893 bytes per parameter, 104 ms to encode, 22 ms to decode). Its times are
a sum of measured parts with 86 ms for the copy over the bus, not a measured training loop, and it keeps a second copy of
the state in video memory.
The time to save a full state (2352 ms) and to load one for recomputation (1.3 s) are from prototype/full_t4.log. Saving was not timed
together with gpu_writer().
Return time is the mean over all steps between two full states, with the state loaded from a RAM disk. Recomputation
gives the exact step only if the data, the code, the same GPU type and repeatable kernels are available.
"""
import argparse

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for name, value in (("params", 162322944), ("state-bytes", 1947875920), ("step-ms", 1416.0),
                    ("replay-bpp", 0.930), ("replay-ms", 75.0), ("decode-s", 0.134), ("replay-load-s", 2.87), ("base-every", 100),
                    ("save-ms", 446.0), ("save-sync-ms", 2352.0), ("load-s", 1.3), ("recompute-s", 1.47),
                    ("delta-bpp", 6.893), ("delta-ms", 190.0), ("delta-decode-s", 0.11)):
    p.add_argument("--" + name, type=type(value), default=value)
a = p.parse_args()
S, P = a.state_bytes, a.params


def row(name, bytes_step, ms, back, worst):
    print("| %s | %.0f | %.0f | %.1f %% | %.1f | %.1f |" % (name, bytes_step / 1e6, bytes_step / 1e6, 100 * ms / a.step_ms, back, worst))


print("| Way | MB per step | GB per 1000 steps | added time | mean return, s | worst return, s |\n| --- | ---: | ---: | ---: | ---: | ---: |")
replay = {}
for c in sorted({10, a.base_every}):
    replay[c] = a.replay_bpp * P + S / c, a.replay_ms + a.save_sync_ms / c, a.replay_load_s + (c - 1) / 2 * a.decode_s
    row("Replay, full state every %d" % c, *replay[c], a.replay_load_s + (c - 1) * a.decode_s)
for k in (1, 5, 10, 20, 50, 100, 1000):
    row("snapshot every %d, recompute" % k, S / k, a.save_ms / k, a.load_s + (k - 1) / 2 * a.recompute_s, a.load_s + (k - 1) * a.recompute_s)
row("XOR delta on the GPU every step (times estimated), full state every %d" % a.base_every, a.delta_bpp * P + S / a.base_every, a.delta_ms,
    a.load_s + (a.base_every - 1) / 2 * a.delta_decode_s, a.load_s + (a.base_every - 1) * a.delta_decode_s)
b, ms, back = replay[a.base_every]
print("\nSnapshots equal Replay (full state every %d) at K = %.1f in bytes, K = %.1f in added time, K = %.0f in mean return time."
      % (a.base_every, S / b, a.save_ms / ms, 1 + 2 * (back - a.load_s) / a.recompute_s))
print("Snapshots with K between %.0f and %.0f are better in all three, wherever recomputation is exact."
      % (max(S / b, a.save_ms / ms), 1 + 2 * (back - a.load_s) / a.recompute_s))
print("One replayed step is as fast as one recomputed step when a step costs %.2f s of GPU time on the machine used for the return." % a.decode_s)
