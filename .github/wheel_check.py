"""Check an installed wheel: copy the frozen-format test out of the checkout and run it there, so that Python imports the
installed package and not the mlcodec_replay/ source folder. Usage: python .github/wheel_check.py PROJECT_DIR"""
import os
import shutil
import subprocess
import sys
import tempfile

project = sys.argv[1]
with tempfile.TemporaryDirectory() as tmp:
    tests = os.path.join(tmp, "tests")
    shutil.copytree(os.path.join(project, "tests", "data", "format_v1"), os.path.join(tests, "data", "format_v1"))
    for name in ("test_format_frozen.py", "format_v1_cases.py"):
        shutil.copy(os.path.join(project, "tests", name), tests)
    subprocess.check_call([sys.executable, "-m", "pytest", "-q", os.path.join("tests", "test_format_frozen.py")], cwd=tmp)
    import mlcodec_replay
    assert os.path.dirname(mlcodec_replay.__file__) != os.path.join(project, "mlcodec_replay"), mlcodec_replay.__file__
    print("installed", mlcodec_replay.__file__)
