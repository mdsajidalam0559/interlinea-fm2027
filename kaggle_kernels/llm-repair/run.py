# Kaggle: format repair (one corrective retry) and correction of unsupported words (fm27/tuning/REPAIR_RULE.md, rule
# written before any run). Output: /kaggle/working/repair_retries.jsonl, /kaggle/working/correct_outputs.jsonl
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
sh(f"{sys.executable} fm27/tuning/repair_correct.py gpu --backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2 "
   f"--outdir /kaggle/working 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("ls -la /kaggle/working")
