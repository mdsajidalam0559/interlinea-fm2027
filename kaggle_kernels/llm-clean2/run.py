# Kaggle: LLM reruns after removing three dev-derived statements from the generic cards (review finding F01).
# (1) split-half validation (generic, generic+auto) on beam-4 dev drafts; (2) new_set test run on beam-4 test drafts.
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
sh("grep -c 'ine mio' fm27/cards_generic/tsu.md; grep -c 'mi==' fm27/cards_generic/ami.md")
M = "--backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2"
sh(f"{sys.executable} fm27/splithalf.py llm {M} --conds generic,generic+auto 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("for f in preds/splithalf_llm_*.jsonl; do cp $f /kaggle/working/clean2_$(basename $f); done")
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split test --langs ami,tsu,eve,ckb --draft preds/pg_zs_b4_test.jsonl "
   f"--card_mode auto {M} --out /kaggle/working/llm_test_clean2_b4.jsonl 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("ls -la /kaggle/working")
