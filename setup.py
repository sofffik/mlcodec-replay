"""Build hooks for mlcodec-replay. Compile the native libraries under mlcodec_replay/_lib and tag the wheel for the
platform (the library is native code, but it does not use the Python C API, so one wheel works for every Python 3).
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
"""
import os
import re
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:                       # older setuptools
    from wheel.bdist_wheel import bdist_wheel

HERE = os.path.dirname(os.path.abspath(__file__))


def pypi_readme():
    """README.md for the PyPI page. PyPI does not resolve relative links, so point them at the files of this version."""
    with open(os.path.join(HERE, 'mlcodec_replay', '__init__.py'), encoding='utf-8') as f:
        version = re.search(r"^__version__ = [\'\"]([^\'\"]+)", f.read(), re.M).group(1)
    with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
        text = f.read()
    page = 'https://github.com/sofffik/mlcodec-replay/blob/v%s/' % version
    raw = 'https://raw.githubusercontent.com/sofffik/mlcodec-replay/v%s/' % version
    text = re.sub(r'(src=|srcset=)"(?!https?:)', lambda m: m.group(1) + '"' + raw, text)
    text = re.sub(r'(!\[[^\]]*\]\()(?!https?:|#)', lambda m: m.group(1) + raw, text)
    return re.sub(r'(\]\(|href=")(?!https?:|mailto:|#)', lambda m: m.group(1) + page, text)


class BuildPyWithLib(build_py):
    def run(self):
        subprocess.check_call([sys.executable, os.path.join(HERE, 'build_lib.py')])
        stale = os.path.join(self.build_lib, 'mlcodec_replay', '_lib')  # files left by an earlier build must not ship
        if os.path.isdir(stale):
            shutil.rmtree(stale)
        super().run()


class BinaryDistribution(Distribution):
    def has_ext_modules(self):            # native library inside: platform-specific, installed to platlib
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _python, _abi, plat = super().get_tag()
        return 'py3', 'none', plat


setup(long_description=pypi_readme(), long_description_content_type='text/markdown', distclass=BinaryDistribution, cmdclass={'build_py': BuildPyWithLib, 'bdist_wheel': PlatformWheel})
