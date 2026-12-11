# Kaggle: concordance word-type glossing with the clean generic + automatic card (fm27/tuning/TYPES_RULE.md):
# split halves of Amis and Tsou, and the test inputs of ami/tsu/eve/ckb, in one vLLM session.
# Output: /kaggle/working/splithalf_types_generic_auto.jsonl, /kaggle/working/types_test_generic_auto.jsonl
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
sh(f"{sys.executable} fm27/splithalf.py types --backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2 --max_model_len 8192 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("cp preds/splithalf_types_generic_auto.jsonl preds/types_test_generic_auto.jsonl /kaggle/working/")
sh("ls -la /kaggle/working")
