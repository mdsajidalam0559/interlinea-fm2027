# Kaggle: re-decode the TEST set with PolyGloss zero-shot, beam 4 + 4-best (dev/tuning used beam 4; v1/v3 test drafts were greedy).
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/polygloss_infer.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "glossing", "regex"], check=True)
jobs = []
for gpu, langs in [("0", "ain,ami,eve,git"), ("1", "jya,ckb,tsu,lez,ntu,nyb")]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    log = open(f"/kaggle/working/test_{gpu}.log", "w")
    jobs.append(subprocess.Popen([sys.executable, "fm27/polygloss_infer.py", "--split", "test", "--langs", langs,
                                  "--out", f"/kaggle/working/pg_zs_test_b4_{gpu}.jsonl", "--beams", "4", "--nbest", "4",
                                  "--bs", "8", "--dtype", "fp32"], env=env, stdout=log, stderr=log))
for j in jobs:
    j.wait()
for g in "01":
    print(open(f"/kaggle/working/test_{g}.log").read()[-600:])
