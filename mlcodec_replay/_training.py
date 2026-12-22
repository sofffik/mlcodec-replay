"""Optional data needed to resume training beyond the optimizer checkpoint.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
from collections import Counter, OrderedDict
import hashlib
import json
import math
import random
import struct

import numpy as np

from ._backend import DecodeError


_MAGIC = b"MLTRAIN1"
_MAPS = {"dict": dict, "ordered": OrderedDict, "counter": Counter}
_DTYPES = ("bool", "uint8", "int8", "int16", "int32", "int64", "float16",
           "bfloat16", "float32", "float64", "complex64", "complex128")


def _integer_tuple_data(values):
    # Python's RNG contains hundreds of plain ints. The JSON codec handles
    # these directly. Check every type so nested tags still go through pack
    # and unpack, even if a single value at the end needs special handling.
    return len(values) >= 64 and all(type(v) is int for v in values)


def _encode(state):
    """Small typed JSON tree followed by dense raw bytes, with no object loader."""
    import torch
    chunks = []

    def pack(x):
        if x is None or type(x) in (bool, int, str):
            return x
        if type(x) is float:
            # Some schedulers use infinity as their initial best score.
            return ["float", x.hex()]
        if type(x) in (list, tuple):
            if type(x) is tuple and _integer_tuple_data(x):
                return ["tuple", x]
            return ["list" if type(x) is list else "tuple", [pack(v) for v in x]]
        for tag, cls in _MAPS.items():
            if type(x) is cls:
                return [tag, [[pack(k), pack(v)] for k, v in x.items()]]
        if isinstance(x, torch.Tensor):
            dtype = str(x.dtype).split(".")[-1]
            if x.layout != torch.strided or dtype not in _DTYPES:
                raise TypeError("training state needs dense tensors of a supported dtype")
            a = x.detach().cpu().resolve_conj().resolve_neg().contiguous()
            chunks.append(a.reshape(-1).view(torch.uint8).numpy().tobytes())
            return ["tensor", [dtype, list(a.shape)]]
        if isinstance(x, (np.ndarray, np.generic)) and x.dtype.kind in "biufc":
            chunks.append(x.tobytes(order="C"))
            return ["array" if isinstance(x, np.ndarray) else "scalar", [x.dtype.str, list(x.shape)]]
        raise TypeError("unsupported training state value of type %s" % type(x).__name__)

    tree = json.dumps(pack(state), separators=(",", ":"), allow_nan=False).encode()
    body = b"".join([_MAGIC, struct.pack("<I", len(tree)), tree, *chunks])
    return body + hashlib.sha256(body).digest()


def _decode(blob):
    import torch
    data = memoryview(blob).cast("B")
    end = len(data) - 32
    if (end < 12 or bytes(data[:8]) != _MAGIC
            or hashlib.sha256(data[:end]).digest() != bytes(data[end:])):
        raise DecodeError("invalid training state or checksum mismatch")
    pos = 12 + struct.unpack_from("<I", data, 8)[0]
    if pos > end:
        raise DecodeError("truncated training state header")
    dtypes = {name: getattr(torch, name) for name in _DTYPES}

    def unpack(x):
        nonlocal pos
        if x is None or type(x) in (bool, int, str):
            return x
        if not isinstance(x, list) or len(x) != 2:
            raise DecodeError("invalid training state entry")
        tag, value = x
        if tag == "float":
            return float.fromhex(value)
        if tag in ("list", "tuple"):
            if tag == "tuple" and type(value) is list and _integer_tuple_data(value):
                return tuple(value)
            return (tuple if tag == "tuple" else list)(unpack(v) for v in value)
        if tag in _MAPS:
            result = _MAPS[tag]()
            for k, v in value:
                key = unpack(k)
                if key in result:
                    raise DecodeError("duplicate key in training state")
                result[key] = unpack(v)
            return result
        if tag not in ("tensor", "array", "scalar"):
            raise DecodeError("unknown training state entry")
        name, shape = value
        if not isinstance(name, str) or not isinstance(shape, list) or any(
                type(i) is not int or i < 0 for i in shape):
            raise DecodeError("invalid training state shape")
        if tag == "tensor":
            dtype = dtypes[name]
            width = torch.empty((), dtype=dtype, device="cpu").element_size()
        else:
            dtype = np.dtype(name)
            if dtype.kind not in "biufc" or dtype.str != name or (tag == "scalar" and shape):
                raise DecodeError("invalid training array")
            width = dtype.itemsize
        start = pos
        pos += math.prod(shape) * width
        if pos > end:
            raise DecodeError("truncated training array")
        raw = data[start:pos]
        if tag == "tensor":
            if not raw:
                return torch.empty(shape, dtype=dtype, device="cpu")
            return torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).view(dtype).reshape(shape)
        array = np.frombuffer(raw, dtype).copy().reshape(shape)
        return array[()] if tag == "scalar" else array

    state = unpack(json.loads(bytes(data[12:pos])))
    if pos != end or not isinstance(state, dict):
        raise DecodeError("invalid training state payload")
    return state


def _class_name(obj):
    return type(obj).__module__ + "." + type(obj).__qualname__


class TrainingState:
    """Capture model buffers, training flags, RNGs and optional stateful components.

    Bind this to the same model as the optimizer. The scheduler and sampler
    must provide state_dict() and load_state_dict(). Each must accept its own
    previously saved state, with any tensors supplied on CPU. Pass explicit
    torch.Generator objects by name, for example generators={"data": gen}.
    The default CUDA RNGs are tracked on devices used by the model.
    """

    def __init__(self, model, *, scheduler=None, sampler=None, generators=None):
        import torch
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        for label, obj in (("scheduler", scheduler), ("sampler", sampler)):
            if obj is not None and not all(callable(getattr(obj, key, None))
                                           for key in ("state_dict", "load_state_dict")):
                raise TypeError("%s must provide state_dict() and load_state_dict()" % label)
        self.model, self.scheduler, self.sampler = model, scheduler, sampler
        self.generators = {} if generators is None else dict(generators)
        for name, gen in self.generators.items():
            if not isinstance(name, str) or not name or not isinstance(gen, torch.Generator):
                raise TypeError("generators must map nonempty names to torch.Generator objects")

    def _components(self):
        return {name: obj for name, obj in (("scheduler", self.scheduler), ("sampler", self.sampler))
                if obj is not None}

    def capture(self):
        """Return an independent byte snapshot. No model parameters are duplicated."""
        import torch
        buffers = dict(self.model.named_buffers())
        devices = {x.device.index for x in self.model.parameters() if x.is_cuda}
        devices.update(x.device.index for x in buffers.values() if x.is_cuda)
        state = {
            "modes": {name: (_class_name(m), m.training) for name, m in self.model.named_modules()},
            "buffers": buffers,
            "components": {k: (_class_name(obj), obj.state_dict()) for k, obj in self._components().items()},
            "python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.get_rng_state(),
            "cuda": {i: torch.cuda.get_rng_state(i) for i in sorted(devices)},
            "generators": {k: (str(g.device), g.get_state()) for k, g in self.generators.items()},
        }
        return _encode(state)

    @staticmethod
    def _validate(saved, live):
        if saved.keys() != live.keys():
            raise DecodeError("training state fields differ")
        for group in ("modes", "buffers", "components", "cuda", "generators"):
            if saved[group].keys() != live[group].keys():
                raise DecodeError("training state %s differ" % group)
        for group in ("modes", "components", "generators"):
            for name, (kind, value) in saved[group].items():
                if kind != live[group][name][0] or (group == "modes" and type(value) is not bool):
                    raise DecodeError("incompatible %s entry %r" % (group, name))
        for name, x in saved["buffers"].items():
            y = live["buffers"][name]
            if type(x) is not type(y) or x.dtype != y.dtype or x.shape != y.shape:
                raise DecodeError("incompatible model buffer %r" % name)
        # A different PyTorch version or generator can use a different state size.
        rngs = [(saved["cpu"], live["cpu"])]
        rngs.extend((x, live["cuda"][i]) for i, x in saved["cuda"].items())
        rngs.extend((x, live["generators"][k][1]) for k, (_, x) in saved["generators"].items())
        for x, y in rngs:
            if type(x) is not type(y) or x.dtype != y.dtype or x.shape != y.shape:
                raise DecodeError("incompatible RNG state")
        # Block unrecognized scheduler fields before invoking its loader.
        if "scheduler" in saved["components"]:
            stored = saved["components"]["scheduler"][1]
            current = live["components"]["scheduler"][1]
            if stored.keys() != current.keys():
                raise DecodeError("incompatible scheduler fields")

    def _apply(self, state):
        import torch
        for name, component in self._components().items():
            component.load_state_dict(state["components"][name][1])
        with torch.no_grad():
            for name, buf in self.model.named_buffers():
                buf.copy_(state["buffers"][name])
        for name, module in self.model.named_modules():
            # train() would also change the flags of every descendant.
            module.training = state["modes"][name][1]
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["cpu"])
        for device, rng in state["cuda"].items():
            torch.cuda.set_rng_state(rng, device)
        for name, gen in self.generators.items():
            gen.set_state(state["generators"][name][1])

    def restore(self, blob):
        """Apply one verified snapshot, undoing partial changes if a loader fails."""
        try:
            saved = _decode(blob)
            original = _decode(self.capture())
            self._validate(saved, original)
        except DecodeError:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError, AttributeError,
                OverflowError, RecursionError) as exc:
            raise DecodeError("invalid training state: %s" % exc) from exc
        try:
            self._apply(saved)
        except BaseException as exc:
            self._apply(original)
            if not isinstance(exc, Exception):
                raise
            raise DecodeError("could not restore training state: %s" % exc) from exc
