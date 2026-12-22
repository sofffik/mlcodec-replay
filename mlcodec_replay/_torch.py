"""PyTorch integration. Importing Replay itself does not require PyTorch.

Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import numpy as np

from ._native import _equal_bytes, choose_kind, scalars
from ._step import _adam_counter, save_step


def _parameter_names(groups, names):
    lookup = {}
    if names is not None:
        for name, p in names:
            if id(p) in lookup or not isinstance(name, str):
                raise ValueError("replay needs one string name per parameter")
            lookup[id(p)] = name
    result = [[lookup.get(id(p), "p%d.%d" % (gi, i)) for i, p in enumerate(g["params"])]
              for gi, g in enumerate(groups)]
    flat = [n for group in result for n in group]
    if len(set(flat)) != len(flat) or len({id(p) for g in groups for p in g["params"]}) != len(flat):
        raise ValueError("replay parameter names and parameters must be unique")
    return result


def _same_state(previous, live):
    """Compare raw bits, including signed zero, NaN payloads and Adam counters."""
    if previous.keys() != live.keys():
        return False
    for name, parts in previous.items():
        other = live[name]
        if parts.keys() != other.keys():
            return False
        for key, a in parts.items():
            b = other[key]
            if a.dtype != b.dtype or a.shape != b.shape:
                return False
            if not _equal_bytes(a, b):
                return False
    return True


def _array(t, p, copy=True):
    import torch
    if t.dtype != torch.float32 or t.layout != torch.strided or t.shape != p.shape:
        raise ValueError("replay needs dense float32 tensors matching the parameter shape")
    # Borrow CPU storage only for immediate comparisons, never for a queued job.
    return t.detach().to("cpu", copy=copy, memory_format=torch.contiguous_format).numpy().reshape(-1)


def _counter(value, group):
    import torch
    # PyTorch initializes Adam state lazily. Match the dtype of the future scalar
    # even when this parameter has never received a gradient.
    if torch.is_tensor(value):
        dtype = value.dtype
        if value.numel() != 1 or dtype not in (torch.float32, torch.float64):
            raise ValueError("replay needs one float32 or float64 Adam counter")
        value = value.item()
    else:
        dtype = torch.float32 if group.get("fused") else torch.get_default_dtype()
    if not (0 <= value < float("inf") and int(value) == value):
        raise ValueError("replay needs a nonnegative integral Adam step")
    return np.array([value], dtype=np.float64 if dtype == torch.float64 else np.float32)


class TorchStepRecorder:
    """Record float32 AdamW, Adam (without weight decay) or SGD optimizer steps.

    Pass model.named_parameters() as names, or use positional names p<group>.<index>.
    Keep the optimizer's parameters and their order fixed for this recorder.
    """
    def __init__(self, optimizer, names=None, level=1, threads=None):
        import torch
        self.opt, self.level, self.threads, self._before = optimizer, level, threads, None
        groups = optimizer.param_groups
        self.names = _parameter_names(groups, names)
        self._params = self._layout()
        self._rows = {name: len(p) for g, group_names in zip(groups, self.names)
                      for name, p in zip(group_names, g["params"]) if p.dim() > 1 and p.numel()}
        for g in groups:
            if g.get("maximize") or g.get("amsgrad") or g.get("differentiable"):
                raise ValueError("TorchStepRecorder: maximize / amsgrad / differentiable are not supported")
            if any(p.dtype != torch.float32 or p.layout != torch.strided for p in g["params"]):
                raise ValueError("TorchStepRecorder: dense float32 parameters only")
        fused = any(g.get("fused") for g in groups)
        cls = type(optimizer)
        if cls is torch.optim.AdamW or (cls is torch.optim.Adam and all(g.get("weight_decay", 0) == 0 for g in groups)):
            self.candidates = ["adamw_fused", "adamw_fused32"] if fused else ["adamw_foreach"]
            if level in ("adaptive", "adaptive2") and all(p.device.type == "cpu" for g in groups for p in g["params"]):
                self.candidates = ["adamw_cpu"]
        elif cls is torch.optim.SGD:
            self.candidates = ["sgd_fused" if fused else "sgd_foreach"]
        else:
            raise ValueError("TorchStepRecorder supports AdamW, Adam without weight decay, and SGD")
        self.kind = self.candidates[0]

    def _layout(self):
        return tuple(tuple(id(p) for p in g["params"]) for g in self.opt.param_groups)

    def _snapshot(self, selected=None, *, copy=True):
        if self._layout() != self._params:
            raise ValueError("optimizer parameters changed since TorchStepRecorder was created")
        out = {}
        for g, names in zip(self.opt.param_groups, self.names):
            for p, name in zip(g["params"], names):
                if selected is not None and name not in selected:
                    continue
                s = self.opt.state.get(p, {})
                d = {"w": _array(p, p, copy)}
                if self.kind.startswith("adamw"):
                    d["step"] = _counter(s.get("step", 0), g)
                    if s:
                        if not {"exp_avg", "exp_avg_sq", "step"} <= s.keys():
                            raise ValueError("incomplete Adam state for %r" % name)
                        d["m"] = _array(s["exp_avg"], p, copy)
                        d["v"] = _array(s["exp_avg_sq"], p, copy)
                elif s.get("momentum_buffer") is not None:
                    d["buf"] = _array(s["momentum_buffer"], p, copy)
                out[name] = d
        return out

    def state(self):
        """A CPU copy of weights and optimizer state, including each Adam step counter.

        Use the state before the first recorded update as the replay base. An Adam
        parameter with no updates has a zero counter and no moment arrays yet.
        """
        return self._snapshot()

    def before_step(self):
        """Call after backward and any gradient processing, immediately before optimizer.step()."""
        self._before = None
        self._before = self._capture()

    def _capture(self, full=False, *, borrow=False):
        """History also needs inactive parameters for its state checksum and failure recovery."""
        grads, meta = {}, []
        for g, names in zip(self.opt.param_groups, self.names):
            for p, name in zip(g["params"], names):
                if p.grad is not None:
                    grads[name] = _array(p.grad, p)
        prev = self._snapshot(None if full else grads, copy=not borrow)
        for g, names in zip(self.opt.param_groups, self.names):
            hp = {k: float(g[k]) for k in ("lr", "eps", "weight_decay", "momentum", "dampening", "nesterov") if k in g}
            if "betas" in g:
                hp["betas"] = tuple(map(float, g["betas"]))
            # Adam counters can differ within one group when gradients are intermittent.
            buckets = {}
            for name in names:
                if name not in grads:
                    continue
                if self.kind.startswith("adamw"):
                    key = (int(prev[name]["step"][0]) + 1, False)
                else:
                    key = (None, bool(hp.get("momentum")) and "buf" not in prev[name])
                buckets.setdefault(key, []).append(name)
            for (step, first), members in sorted(buckets.items()):
                meta.append({"hp": hp, "names": members, "step": step, "first": first})
        return prev, grads, meta

    def save(self, path, fsync=False):
        """Call immediately after optimizer.step(). Return the file size in bytes."""
        if self._before is None:
            raise RuntimeError("TorchStepRecorder.save: call before_step() before optimizer.step()")
        prev, grads, meta = self._before
        new = self._snapshot(grads)
        groups = self._groups(prev, grads, meta, new)
        size = save_step(path, self.kind, groups, prev, grads, new, self.level, self.threads, fsync)
        self._before = None
        return size

    def _groups(self, prev, grads, meta, new):
        for m in meta:
            if m["step"] is not None:
                for name in m["names"]:
                    counter = new[name]["step"]
                    if int(counter[0]) != m["step"] or counter.dtype != prev[name]["step"].dtype:
                        raise ValueError("expected exactly one Adam update for %r" % name)
        if meta and len(self.candidates) > 1:
            self.kind = choose_kind(self.candidates, meta, prev, grads, new)
            self.candidates = [self.kind]
        return [{"scalars": scalars(self.kind, m["hp"], m["step"], m["first"]), "names": m["names"],
                 "rows": {n: self._rows[n] for n in m["names"] if n in self._rows}} for m in meta]


def _restore_plan(optimizer, state, names):
    """Validate the entire input before overwriting even the first parameter."""
    import torch
    recorder = TorchStepRecorder(optimizer, names)
    adam = recorder.kind.startswith("adamw")
    extra = set(state).difference(name for group in recorder.names for name in group)
    if extra:
        raise ValueError("unexpected replay parameters: %r" % extra)
    for g, group_names in zip(optimizer.param_groups, recorder.names):
        for p, name in zip(g["params"], group_names):
            d = state.get(name)
            if not isinstance(d, dict) or "w" not in d:
                raise ValueError("missing replay weights for %r" % name)
            if adam:
                if set(d) not in ({"w"}, {"w", "step"}, {"w", "m", "v", "step"}):
                    raise ValueError("Adam moments require both m and v and an explicit step for %r" % name)
            elif set(d) not in ({"w"}, {"w", "buf"}):
                raise ValueError("invalid SGD state for %r" % name)
            tensors = {}
            for part, key in (("w", "w"), ("m", "exp_avg"), ("v", "exp_avg_sq"), ("buf", "momentum_buffer")):
                if part in d:
                    a = np.asarray(d[part])
                    if a.dtype != np.float32 or a.shape not in ((p.numel(),), tuple(p.shape)):
                        raise ValueError("invalid dtype or shape for %s/%s" % (name, part))
                    tensors[key] = torch.from_numpy(np.ascontiguousarray(a)).reshape(p.shape)
            if "step" in d:
                c = _adam_counter(d)
                if "m" in d:
                    # Non-capturable, non-fused Adam keeps its scalar on CPU, including for CUDA parameters.
                    device = p.device if g.get("capturable") or g.get("fused") else "cpu"
                    tensors["step"] = torch.from_numpy(c.reshape(())).to(device=device, copy=True)
            yield p, tensors.pop("w"), tensors


def apply_state(optimizer, state, names=None):
    """Restore parameters, moments, per-parameter Adam counters and SGD buffers.

    Use the original optimizer settings and naming scheme. Legacy Adam snapshots
    with moments need their actual counters supplied as 'step' arrays. The step
    files alone cannot determine those counters from an arbitrary starting point.
    """
    import torch
    plan = list(_restore_plan(optimizer, state, names))
    with torch.no_grad():
        for p, w, tensors in plan:
            p.copy_(w)
            if not tensors:
                optimizer.state.pop(p, None)  # return to PyTorch's lazy, uninitialized state
                continue
            s = optimizer.state[p]
            for key, src in tensors.items():
                if key == "step":
                    s[key] = src
                elif key in s and s[key] is not None:
                    s[key].copy_(src)
                else:
                    s[key] = src.to(device=p.device, copy=True)
