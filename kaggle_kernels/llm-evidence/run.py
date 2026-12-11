# Kaggle: unseen-form evidence on two-reference episodes (fm27/tuning/EVIDENCE_RULE.md, rule written before any run):
# conditions C0 (current prompt), C1 (+ analyses of unattested words; only changed prompts generated), C2 (no
# dictionary), then the C1 test prompts that change (225; the others keep the submitted outputs), in one vLLM session.
# Output: /kaggle/working/episodes_llm_C{0,1,2}.jsonl, /kaggle/working/llm_test_hints_b4.jsonl
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
M = "--backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2"
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
sh(f"{sys.executable} fm27/episodes.py llm {M} --conds C0,C1,C2 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("cp preds/episodes_llm_C*.jsonl /kaggle/working/")
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split test --langs ami,tsu,eve,ckb --draft preds/pg_zs_b4_test.jsonl "
   f"--card_mode auto --hints --only_hinted {M} --out /kaggle/working/llm_test_hints_b4.jsonl 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("ls -la /kaggle/working")
