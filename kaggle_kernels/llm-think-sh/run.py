# Kaggle: split-half validation of the LLM with Qwen3 thinking mode on (generic + automatic card), for the
# adoption rule in fm27/tuning/THINKING_RULE.md. Output: /kaggle/working/splithalf_llm_generic_auto_think.jsonl
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
M = "--backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2 --max_model_len 16384"
sh(f"{sys.executable} fm27/splithalf.py llm {M} --conds generic+auto --thinking --tag _think 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("cp preds/splithalf_llm_generic_auto_think.jsonl /kaggle/working/")
sh("ls -la /kaggle/working")
