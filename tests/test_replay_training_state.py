"""The optional training context must reproduce a real next batch and forward pass."""
from collections import Counter
from pathlib import Path
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlcodec_replay import DecodeError
from mlcodec_replay._training import TrainingState

try:
    import torch
except ImportError:
    torch = None


class _Sampler:
    def __init__(self):
        self.index = 0
        self.order = torch.arange(9, dtype=torch.int64)
        self.extra = {1: (np.array([[2., 4.]], dtype=np.float32), [np.int16(7), None])}

    def state_dict(self):
        return dict(index=self.index, order=self.order, extra=self.extra)

    def load_state_dict(self, data):
        self.index = data["index"]
        self.order = data["order"]
        self.extra = data["extra"]
        if self.index < 0:
            raise ValueError("bad sampler position")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingStateTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        random.seed(17)
        np.random.seed(19)
        torch.manual_seed(23)
        self.model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Dropout(0.4),
                                         torch.nn.Dropout(0.1))
        self.model[2].eval()
        self.opt = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.schedule = torch.optim.lr_scheduler.MultiStepLR(self.opt, milestones=[1, 2, 2])
        self.sampler = _Sampler()
        self.gen = torch.Generator().manual_seed(31)
        self.context = TrainingState(self.model, scheduler=self.schedule, sampler=self.sampler,
                                     generators={"loader": self.gen})

    def test_repeat_next_forward_pass_with_sampler_and_scheduler(self):
        self.model(torch.randn(3, 4))
        self.opt.step()
        self.schedule.step()
        self.sampler.index = 3
        blob = self.context.capture()
        self.assertIsInstance(blob, bytes)

        def sample():
            x = torch.randn(8, 4, generator=self.gen) * random.random() + np.random.normal()
            return x, self.model(x)

        expected = sample()
        self.model.eval()
        self.model[2].train()
        self.opt.step()
        self.schedule.step()
        self.sampler.index = 4
        self.sampler.order.fill_(-1)
        self.sampler.extra[1][0].fill(-1)
        self.context.restore(blob)
        self.assertEqual(self.context.capture(), blob)
        self.assertTrue(self.model[0].training)
        self.assertTrue(self.model[1].training)
        self.assertFalse(self.model[2].training)
        self.assertEqual(self.model[0].num_batches_tracked.item(), 1)
        self.assertEqual(self.schedule.last_epoch, 1)
        self.assertIsInstance(self.schedule.milestones, Counter)
        self.assertEqual(self.schedule.milestones[2], 2)
        self.assertEqual(self.sampler.index, 3)
        self.assertEqual(self.sampler.order.tolist(), list(range(9)))
        self.assertIsInstance(self.sampler.extra[1][1][0], np.int16)
        np.testing.assert_array_equal(self.sampler.extra[1][0], [[2., 4.]])
        for a, b in zip(sample(), expected):
            self.assertTrue(torch.equal(a, b))

    def test_buffers_keep_exact_bits_but_weights_are_left_to_replay(self):
        self.model.register_buffer("empty", torch.empty(2, 0, dtype=torch.bfloat16))
        self.model.register_buffer("bf16", torch.tensor([0., -0., 1.], dtype=torch.bfloat16))
        self.model.register_buffer("mask", torch.eye(4, dtype=torch.bool).t(), persistent=False)
        blob = self.context.capture()
        with torch.no_grad():
            self.model[0].weight.add_(1.)
            self.model.bf16.zero_()
            self.model.mask.fill_(True)
        self.context.restore(blob)
        self.assertEqual(self.context.capture(), blob)
        self.assertTrue(torch.equal(self.model[0].weight, torch.full((4,), 2.)))

    def test_mismatched_context_and_corruption_fail_without_mutation(self):
        blob = self.context.capture()
        for payload in (blob[:9], blob[:-1], blob + b"x", blob[:80] + bytes([blob[80] ^ 1]) + blob[81:],
                        TrainingState(self.model).capture()):
            with self.assertRaises(DecodeError):
                self.context.restore(payload)
            self.assertEqual(self.context.capture(), blob)
        other = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(0.4),
                                    torch.nn.Dropout(0.1))
        context = TrainingState(other, sampler=self.sampler, scheduler=self.schedule,
                                generators={"loader": self.gen})
        before = context.capture()
        with self.assertRaisesRegex(DecodeError, "buffer"):
            context.restore(blob)
        self.assertEqual(context.capture(), before)

    def test_partial_loader_failure_restores_previous_context(self):
        self.sampler.index = -1
        bad = self.context.capture()
        self.sampler.index = 8
        self.sampler.order.add_(1)
        self.opt.step()
        self.schedule.step()
        self.model(torch.randn(3, 4))
        before = self.context.capture()
        with self.assertRaisesRegex(DecodeError, "bad sampler position"):
            self.context.restore(bad)
        self.assertEqual(self.context.capture(), before)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_model_restores_default_and_named_rng(self):
        device = torch.cuda.current_device()
        self.addCleanup(torch.cuda.set_rng_state, torch.cuda.get_rng_state(device), device)
        self.model.cuda(device)
        gen = torch.Generator(device="cuda").manual_seed(217)
        context = TrainingState(self.model, generators={"cuda_loader": gen})
        before = context.capture()
        x, y = torch.rand(8, device="cuda"), torch.rand(8, device="cuda", generator=gen)
        self.model(torch.randn(4, 4, device="cuda"))
        context.restore(before)
        self.assertEqual(self.model[0].num_batches_tracked.item(), 0)
        self.assertTrue(torch.equal(x, torch.rand(8, device="cuda")))
        self.assertTrue(torch.equal(y, torch.rand(8, device="cuda", generator=gen)))

    def test_reject_unsupported_components_and_unsafe_values(self):
        with self.assertRaises(TypeError):
            TrainingState(self.model, sampler=iter(range(2)))
        with self.assertRaises(TypeError):
            TrainingState(self.model, generators={"bad": object()})
        for item in (np.array([None], dtype=object), object(), lambda: 1):
            self.sampler.extra = item
            with self.assertRaisesRegex(TypeError, "unsupported"):
                self.context.capture()


if __name__ == "__main__":
    unittest.main()
