"""A small NVRTC and CUDA driver binding on PyTorch's context and stream. No extra packages.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
"""
import ctypes as C
from functools import lru_cache
import glob
import os
from pathlib import Path

import torch

HERE = Path(__file__).parent


def _nvrtc():
    lib = Path(torch.__file__).parent
    if os.name == "nt":
        patterns = [lib / "lib" / "nvrtc64_*.dll"]
    else:
        patterns = [lib.parent / "nvidia" / "**" / "libnvrtc.so.*", lib / "lib" / "libnvrtc*",
                    "/usr/local/cuda*/lib64/libnvrtc.so.*"]
    for pattern in patterns:
        for f in sorted(glob.glob(str(pattern), recursive=True)):
            if "builtins" not in f:
                try:
                    return C.CDLL(f)
                except OSError:
                    pass
    raise OSError("the CUDA run-time compiler (NVRTC) of this PyTorch installation was not found")


@lru_cache(maxsize=None)
def kernels(device, names):
    """One compiled module per device and process. It stays loaded, so reopening a writer costs neither time nor memory."""
    return Kernels(device, names)


class Kernels:
    """The kernels compiled for one device. Its context must be current, which torch ensures inside torch.cuda.device."""

    def __init__(self, device, names):
        with torch.cuda.device(device):
            torch.zeros(1, device=device)
            self._cu, rt = C.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1"), _nvrtc()
            program, size = C.c_void_p(), C.c_size_t()

            def ok(code, what):
                if code:
                    raise RuntimeError("%s failed with code %d" % (what, code))
            source = (HERE / "kernels.cu").read_bytes()
            ok(rt.nvrtcCreateProgram(C.byref(program), source, b"kernels.cu", 0, None, None), "nvrtcCreateProgram")
            options = [b"--gpu-architecture=compute_%d%d" % torch.cuda.get_device_capability(device), b"--fmad=false",
                       b"--prec-div=true", b"--prec-sqrt=true", b"--ftz=false", b"-I" + os.fsencode(HERE)]
            if rt.nvrtcCompileProgram(program, len(options), (C.c_char_p * len(options))(*options)):
                rt.nvrtcGetProgramLogSize(program, C.byref(size))
                log = C.create_string_buffer(size.value)
                rt.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode(errors="replace"))
            ok(rt.nvrtcGetPTXSize(program, C.byref(size)), "nvrtcGetPTXSize")
            ptx = C.create_string_buffer(size.value)
            ok(rt.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
            rt.nvrtcDestroyProgram(C.byref(program))
            self._module, self._f = C.c_void_p(), {}
            ok(self._cu.cuModuleLoadData(C.byref(self._module), ptx), "cuModuleLoadData")
            for name in names:
                f = self._f[name] = C.c_void_p()
                ok(self._cu.cuModuleGetFunction(C.byref(f), self._module, name.encode()), name)

    def __call__(self, name, blocks, *args, block=256):
        """Launch on torch's current stream. Tensors become pointers, integers 32-bit values."""
        values = [C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else C.c_int(a) for a in args]
        pointers = (C.c_void_p * len(values))(*[C.addressof(v) for v in values])
        code = self._cu.cuLaunchKernel(self._f[name], max(1, blocks), 1, 1, block, 1, 1, 0,
                                       C.c_void_p(torch.cuda.current_stream().cuda_stream), pointers, None)
        if code:
            raise RuntimeError("launching %s failed with code %d" % (name, code))
