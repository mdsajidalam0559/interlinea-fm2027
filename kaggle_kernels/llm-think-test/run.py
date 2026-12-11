# Kaggle: new_set test run of the LLM with Qwen3 thinking mode on (generic + automatic card, beam-4 test drafts).
# Used only if the split-half rule in fm27/tuning/THINKING_RULE.md holds. Output: /kaggle/working/llm_test_think_b4.jsonl
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
M = "--backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2 --max_model_len 16384 --thinking"
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split test --langs ami,tsu,eve,ckb --draft preds/pg_zs_b4_test.jsonl "
   f"--card_mode auto {M} --out /kaggle/working/llm_test_think_b4.jsonl 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("ls -la /kaggle/working")
