# Kaggle script: PolyGloss (released checkpoint) zero-shot on FM2027 dev + test.
# Dev on GPU0, test on GPU1 in parallel; n-best kept for later reranking.
import glob, os, shutil, subprocess, sys

src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/polygloss_infer.py", recursive=True)[0])
root = os.path.dirname(src)
work = "/kaggle/working/fm"
shutil.copytree(root, work, dirs_exist_ok=True)
os.chdir(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "glossing", "regex"], check=True)
subprocess.run(["nvidia-smi"])

jobs = []
for gpu, split in [("0", "dev"), ("1", "test")]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    log = open(f"/kaggle/working/{split}.log", "w")
    jobs.append(subprocess.Popen([sys.executable, "fm27/polygloss_infer.py", "--split", split,
                                  "--out", f"/kaggle/working/pg_zs_{split}.jsonl",
                                  "--beams", "4", "--nbest", "4", "--bs", "8"], env=env, stdout=log, stderr=log))
for j in jobs:
    j.wait()
for split in ["dev", "test"]:
    print(open(f"/kaggle/working/{split}.log").read()[-1500:])
subprocess.run([sys.executable, "fm27/evaluate.py", "/kaggle/working/pg_zs_dev.jsonl"])
