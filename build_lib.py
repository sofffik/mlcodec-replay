"""Build the C libraries of mlcodec-replay into mlcodec_replay/_lib/.
  fdl4      (src_c/fdl4.c)    the codec; whole-number arithmetic only, so every compiler writes and reads the same bytes
  mlreplay  (src_c/replay.c)  the optimizer-step replay; floating point, built so that every CPU gives
                              the same bits: -ffp-contract=off (no fused multiply-add the source does not ask for), no
                              fast-math, and on x86-64 -mfma so the explicit fma() calls are single instructions
The --replay-only flag is accepted and changes nothing: these two libraries are all this package has.
Compilers tried, in order: clang (it produces the fastest decoder for this code), then cc / gcc, then zig (pip install ziglang).
On Windows only zig is tried (the code uses GCC/Clang builtins, not MSVC).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import platform
import shlex
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(here, 'mlcodec_replay', '_lib')
os.makedirs(outdir, exist_ok=True)
for old in os.listdir(outdir):                      # keep only the libraries themselves in the package
    os.remove(os.path.join(outdir, old))


def libname(base):
    return {'win32': base + '.dll', 'darwin': 'lib' + base + '.dylib'}.get(sys.platform, 'lib' + base + '.so')


# Left alone, zig uses every instruction of the building machine, AVX-512 too, and the library then dies on other processors.
zig = [sys.executable, '-m', 'ziglang', 'cc', '-mcpu=baseline']
arch = shlex.split(os.environ.get('ARCHFLAGS', '')) if sys.platform == 'darwin' else []
if sys.platform == 'darwin':
    compilers = [['clang'] + arch, ['cc'] + arch, zig]
elif sys.platform == 'win32':
    compilers = [zig]
else:
    compilers = [['clang'], ['cc'], ['gcc'], zig]


def fma_flags():
    """-mfma for x86-64 targets only (ARM64 always has fma); a universal macOS build passes it to the x86-64 half."""
    if 'x86_64' in arch and 'arm64' in arch:
        return ['-Xarch_x86_64', '-mfma']
    if arch:
        return ['-mfma'] if 'x86_64' in arch else []
    return ['-mfma'] if platform.machine().lower() in ('x86_64', 'amd64') else []


def build(src, base, opt):
    out = os.path.join(outdir, libname(base))
    flags = ['-shared', '-fvisibility=hidden'] + opt + ['-o', out, os.path.join(here, 'src_c', src)]
    if sys.platform != 'win32':
        flags = ['-fPIC', '-pthread'] + flags
    for cc in compilers:
        try:
            r = subprocess.run(cc + flags, capture_output=True, text=True)
        except OSError:
            continue
        if r.returncode == 0 and os.path.exists(out):
            print('built', out, 'with', ' '.join(cc))
            return libname(base)
        print('compiler', ' '.join(cc), 'failed on', src + ':', (r.stderr or '')[:300])
    sys.exit('no working C compiler found for %s (try: pip install ziglang)' % src)


keep = {build('fdl4.c', 'fdl4', ['-O3', '-ffp-contract=off']),
        # sqrtf never needs to set errno here. Allow SIMD while keeping exact IEEE operations.
        build('replay.c', 'mlreplay', ['-O3', '-fno-fast-math', '-ffp-contract=off',
                                      '-fno-math-errno'] + fma_flags())}
for extra in os.listdir(outdir):                    # zig on Windows also writes .lib / .pdb
    if extra not in keep:
        os.remove(os.path.join(outdir, extra))
