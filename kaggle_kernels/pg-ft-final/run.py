# Kaggle: fine-tune PolyGloss ByT5-large on FM2027 clean train (2xT4 DDP, fp16 AMP), then dev+test inference.
import glob, os, shutil, subprocess, sys, json

src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/finetune_polygloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "glossing", "regex"], check=True)
subprocess.run(["nvidia-smi"])
out = "/kaggle/working/pg_ft_final"
args = os.environ.get("FT_ARGS", "")
cmd = ["torchrun", "--nproc_per_node", "2", "fm27/finetune_polygloss.py", "--out", out,
       "--epochs", "3", "--lr", "1e-4", "--max_tokens", "3500", "--accum", "6", "--amp", "none",
       "--caps", "ain:2500,jya:2500", "--upsample", "git:4,ami:10,tsu:6,eve:30,ckb:30", "--extra_train", "data/dev.jsonl", "--drop_glosslm_langs", "ami,tsu,eve,cent1972,kurd1259,nort2641", "--max_minutes", "560", "--grad_ckpt"]
print(" ".join(cmd), flush=True)
r = subprocess.run(cmd)
print("train exit", r.returncode, flush=True)
if r.returncode == 3:  # fp16 overflow storm -> retry in fp32 with smaller batches
    cmd[cmd.index("--amp") + 1] = "none"
    cmd[cmd.index("--max_tokens") + 1] = "3000"
    print("RETRY fp32:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    print("train exit", r.returncode, flush=True)
shutil.rmtree(f"{out}/last", ignore_errors=True)  # keep output small; best is what we use

ck = f"{out}/best"
jobs = []
for gpu, split in [("0", "dev"), ("1", "test")]:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    log = open(f"/kaggle/working/ft_{split}.log", "w")
    jobs.append(subprocess.Popen([sys.executable, "fm27/polygloss_infer.py", "--model", ck, "--split", split,
                                  "--out", f"/kaggle/working/pg_ft_final_{split}.jsonl", "--beams", "4", "--nbest", "4",
                                  "--bs", "8", "--dtype", "fp32"], env=env, stdout=log, stderr=log))
for j in jobs:
    j.wait()
for split in ["dev", "test"]:
    print(open(f"/kaggle/working/ft_{split}.log").read()[-800:])
subprocess.run([sys.executable, "fm27/evaluate.py", "/kaggle/working/pg_ft_dev.jsonl"])
