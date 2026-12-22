"""Matrix gradients (zero rows, common vectors) and gradients scaled by clipping. Everything must return bit for bit."""
import unittest

import numpy as np

from mlcodec_replay import _adaptive, _stream
from mlcodec_replay import _step as S
from mlcodec_replay._backend import DecodeError, as_bf16
from mlcodec_replay._native import replay, scalars

HP = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01}


def table(rows=600, cols=96, rank=2, noise=0.02, seed=0):
    """Rows that are multiples of a few vectors, with zero rows and scales over many powers of two."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(rows, rank)) @ r.normal(size=(rank, cols))
    x = (x + noise * r.normal(size=x.shape)) * np.exp(r.normal(-8, 4, (rows, 1)))
    x[r.random(rows) < 0.2] = 0
    return _stream.widen(_stream.bf16(x.astype(np.float32)))


def words(g):
    return (g.view(np.uint32) >> 16).astype(np.uint16)


class Coder(unittest.TestCase):
    def back(self, w, rows, dtype):
        a = as_bf16(w) if dtype == "bfloat16" else w.view(np.float32)
        codec, blob = _adaptive.gradient(a, 2, rows)
        r = _adaptive.read_gradient(codec, blob, dtype, w.size, 2, rows)
        np.testing.assert_array_equal(np.asarray(r).view(w.dtype), w)
        return codec, blob

    def test_common_vectors_save_space(self):
        g = table().reshape(-1)
        codec, blob = self.back(words(g), 600, "bfloat16")
        self.assertEqual(codec, "stream")
        plain = _adaptive.gradient(as_bf16(words(g)), 2, 0)[1]
        self.assertLess(len(blob), 0.75 * len(plain))

    def test_float32_and_special_values(self):
        r = np.random.default_rng(1)
        g = table().reshape(-1).copy()
        g += np.where(g != 0, g * r.normal(size=g.size).astype(np.float32) * 1e-4, 0)
        w = g.view(np.uint32).copy()
        self.back(w, 600, "float32")
        for i, bits in enumerate((0x7F800000, 0xFF800000, 0x7FC12345, 0xFFA00001, 0x80000000, 1, 0x7F7FFFFF)):
            w[i * 977 + 5] = bits
        self.back(w, 600, "float32")
        h = (w >> 16).astype(np.uint16)
        self.back(h, 600, "bfloat16")

    def test_parts_have_their_own_scale(self):
        r = np.random.default_rng(2)
        one = r.normal(size=(400, 256)).astype(np.float32)
        far = one * np.exp2(r.integers(-60, 60, (400, 1))).astype(np.float32)
        size = [len(self.back(words(x.reshape(-1).copy()), 0, "bfloat16")[1]) for x in (one, far)]
        self.assertLess(size[1], size[0] * 1.03)               # scales that differ by row cost nothing
        far[r.random(400) < 0.5] = 0
        self.assertLess(len(self.back(words(far.reshape(-1).copy()), 0, "bfloat16")[1]), size[0] * 0.6)

    def test_any_bits(self):
        r = np.random.default_rng(4)
        for n in (4096, 4097, 5119, 5121, 40000):              # arbitrary words, also with exponents far apart in one part
            self.back(r.integers(0, 2 ** 32, n, np.uint32), 0, "float32")
            self.back(r.integers(0, 2 ** 16, n, np.uint16), 0, "bfloat16")
            x = np.where(r.random(n) < 0.5, 1e-38, 1e38).astype(np.float32)
            self.back(x.view(np.uint32).copy(), 0, "float32")
            x[r.random(n) < 0.99] = 0
            self.back(words(x), 0, "bfloat16")

    def test_odd_shapes(self):
        for rows, cols in ((32, 512), (512, 32), (4001, 33), (1, 20000), (20000, 1), (128, 128)):
            x = np.random.default_rng(rows).normal(size=rows * cols).astype(np.float32)
            self.back(words(x), rows, "bfloat16")
        z = np.zeros(20000, np.uint16)
        z[3::100] = 0x8000                              # -0 is not a zero row
        self.back(z, 100, "bfloat16")

    def test_damage_is_found(self):
        g = words(table().reshape(-1))
        codec, blob = _adaptive.gradient(as_bf16(g), 1, 600)
        self.assertEqual(codec, "stream")
        r = np.random.default_rng(3)
        for i in [*range(0, 60), *r.integers(60, len(blob), 300)]:
            bad = bytearray(blob)
            bad[i] ^= 1 << int(r.integers(8))
            try:
                x = _adaptive.read_gradient(codec, bytes(bad), "bfloat16", g.size, 1, 600)
            except (DecodeError, ValueError):
                continue
            np.testing.assert_array_equal(np.asarray(x).view(np.uint16), g)   # only spare bits may go unnoticed
        for cut in (0, 5, 20, 40, len(blob) // 2, len(blob) - 1):
            with self.assertRaises((DecodeError, ValueError)):
                _adaptive.read_gradient(codec, blob[:cut], "bfloat16", g.size, 1, 600)


class Clipping(unittest.TestCase):
    def test_factor_is_found(self):
        r = np.random.default_rng(5)
        g = _stream.widen(_stream.bf16((r.normal(size=60000) * np.exp(r.normal(-6, 3, 60000))).astype(np.float32)))
        g[::7] = 0
        for factor in [*r.random(40).astype(np.float32), np.float32(1 / 3), np.float32(0.020837193354964256)]:
            x = g * factor
            found = _stream.unscale(x, None, 2)
            self.assertIsNotNone(found, factor)
            np.testing.assert_array_equal(_stream.rescale(*found, 2).view(np.uint32), x.view(np.uint32))

    def test_tiny_products_and_other_values(self):
        r = np.random.default_rng(6)
        g = _stream.widen(_stream.bf16(r.normal(size=60000).astype(np.float32)))
        g[40000:] *= np.float32(2.0 ** -122)
        x = g * np.float32(0.0208371933)
        found = _stream.unscale(x, None, 2)
        self.assertIsNotNone(found)
        np.testing.assert_array_equal(_stream.rescale(*found, 1).view(np.uint32), x.view(np.uint32))
        self.assertIsNone(_stream.unscale(r.normal(size=60000).astype(np.float32), None, 2))
        x[12345] = np.nextafter(x[12345], np.float32(9))
        self.assertIsNone(_stream.unscale(x, 0.0208371933, 2))


class Files(unittest.TestCase):
    def step(self, factor):
        r = np.random.default_rng(8)
        prev, grads = {}, {}
        for i, (rows, cols) in enumerate(((600, 96), (64, 300), (5, 7), (1, 9000))):
            g = table(rows, cols, seed=i) if rows > 9 else r.normal(size=(rows, cols)).astype(np.float32)
            g = _stream.widen(_stream.bf16(g)) * np.float32(factor or 1)
            if not factor:                                     # full float32 gradients
                g = (g * (1 + 1e-3 * r.normal(size=g.shape))).astype(np.float32)
            name = "t%d" % i
            grads[name] = g
            prev[name] = {"w": r.normal(size=g.shape).astype(np.float32), "m": g * np.float32(0.5),
                          "v": g * g, "step": np.array([4], np.float32)}
        sc = scalars("adamw_fused32", HP, 5)
        new = {}
        for name, p in prev.items():
            q = replay("adamw_fused32", sc, p, grads[name])
            new[name] = {k: a.reshape(p["w"].shape) for k, a in q.items()}
            new[name]["step"] = p["step"] + 1
        new["t0"]["w"].reshape(-1)[17] += 1                    # a value the prediction does not know
        return [{"scalars": sc, "names": list(prev)}], prev, grads, new

    def test_round_trip_and_same_bytes_for_any_thread_count(self):
        for factor in (1, 0.0208371933, 0):
            args = self.step(factor)
            blob = S.encode_step("adamw_fused32", *args, level="adaptive", threads=1)
            for threads in (2, 7, None):
                self.assertEqual(blob, S.encode_step("adamw_fused32", *args, level="adaptive", threads=threads))
                got = S.load_step(blob, args[1], threads=threads)
                for name, parts in args[3].items():
                    for key, a in parts.items():
                        self.assertEqual(got[name][key].tobytes(), a.tobytes(), (name, key))
            kinds = {t["grad_dtype"] for t in S.step_info(blob)["tensors"]}
            self.assertIn({1: "bfloat16", 0: "float32"}.get(factor, "scaled-bfloat16"), kinds)
            self.assertIn("stream", {t["codecs"]["g"] for t in S.step_info(blob)["tensors"]})
            self.assertEqual(S.step_stats(blob)["total_bytes"], len(blob))

    def test_clipping_costs_almost_nothing(self):
        sizes = [len(S.encode_step("adamw_fused32", *self.step(f), level="adaptive")) for f in (1, 0.0208371933)]
        self.assertLess(sizes[1], sizes[0] * 1.02 + 200)

    def test_a_large_tensor_uses_all_threads(self):
        args = self.step(0.7)
        before = S._LARGE
        want = S.encode_step("adamw_fused32", *args, level="adaptive")
        try:
            S._LARGE = 1000
            blob = S.encode_step("adamw_fused32", *args, level="adaptive")
            got = S.load_step(blob, args[1])
        finally:
            S._LARGE = before
        self.assertEqual(len(blob), len(want))
        self.assertEqual(got["t0"]["w"].tobytes(), args[3]["t0"]["w"].tobytes())


if __name__ == "__main__":
    unittest.main()
