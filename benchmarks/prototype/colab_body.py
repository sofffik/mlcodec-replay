"""Runs on the Colab machine (runner convention: /content/<name>.log and .done)."""
import os, subprocess, sys, time
NAME = os.path.basename(__file__).replace("_body.py", ""); LOG = "/content/%s.log" % NAME; t0 = time.time()
SMOKE = os.path.exists("/content/%s_smoke" % NAME)
def log(s): open(LOG, "a").write(s.rstrip() + "\n")
def sh(c, limit=600):
    try: p = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=limit); return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e: return 124, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else "", "TIMEOUT"
try:
    log(sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content /dev/shm; python -c 'import torch,transformers,numpy;print(torch.__version__,transformers.__version__,numpy.__version__)'")[1])
    os.makedirs("/content/r", exist_ok=True); rc, o, e = sh("cd /content/r && tar xzf /content/replay_src.tgz && python build_lib.py"); log("build %d %s" % (rc, e[-300:] if rc else ""))
    rc, o, e = sh("pip install -q zstandard; pip install -q nvidia-nvcomp-cu13 || pip install -q nvidia-nvcomp-cu12"); log("pip %d %s" % (rc, e[-300:]))
    os.chdir("/content/r"); os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    prep = """
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
d=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train'); t=AutoTokenizer.from_pretrained('EleutherAI/pythia-160m')
ids=t('\\n'.join(d['text']))['input_ids']; torch.save(torch.tensor(ids),'tokens.pt'); print('tokens',len(ids))
"""
    open("prep.py", "w").write(prep); rc, o, e = sh("python prep.py"); log("prep %d %s %s" % (rc, o, e[-300:] if rc else ""))
    D, M = "--work /content/w", "--work /dev/shm/w"
    jobs = [l.strip() for l in open("/content/r/benchmarks/gpu/jobs.txt") if l.strip() and l[0] != "#"]
    if SMOKE: jobs = [j + " --tiny --steps 2" for j in jobs]
    log("test " + " ".join(sh("python research/replay-gpu/test_gpu.py")[1].splitlines()[-1:]))
    for j in jobs:
        j = j.replace("DISK", D).replace("SHM", M); s = time.time(); rc, o, e = sh("python benchmarks/gpu/replay_gpu.py " + j)
        for l in o.splitlines():
            if l.startswith("RES "): log(l)
        killed = j.startswith("crash") and "--check" not in j
        log("JOB %s | rc %d | %.0f s | total %.0f s %s" % (j, rc, time.time() - s, time.time() - t0, "" if rc == 0 or killed else "ERR " + e[-900:]))
except Exception as ex: log("CRASH " + repr(ex))
open("/content/%s.done" % NAME, "w").write("x")
