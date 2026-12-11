# Kaggle: final LLM runs with CLEAN generic cards (no word that occurs only in test):
# (1) split-half validation (generic, generic+auto), (2) main new_set test run (generic + auto card from all dev).
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
M = "--backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2"
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split test --langs ami,tsu,eve,ckb --draft preds/pg_zs_test.jsonl "
   f"--card_mode auto {M} --out /kaggle/working/llm_main_test_clean.jsonl 2>&1 | grep -v 'it/s' | grep -vi warn")
sh(f"{sys.executable} fm27/splithalf.py llm {M} --conds generic,generic+auto 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("cp preds/splithalf_llm_*.jsonl /kaggle/working/ 2>/dev/null; ls -la /kaggle/working")
