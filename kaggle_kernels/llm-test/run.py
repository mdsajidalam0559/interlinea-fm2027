# Kaggle: LLM test-time runs (type-mode concordance + sentence-mode correction) for the new_set languages.
import glob, os, shutil, subprocess, sys

MODEL = os.environ.get("LLM", "Qwen/Qwen3-32B-AWQ")
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
common = f"--backend vllm --model {MODEL} --tp 2"
sh(f"{sys.executable} fm27/llm_types.py --split test --langs ami,tsu,jya --drafts preds/pg_zs_dev.jsonl,preds/pg_zs_test.jsonl "
   f"{common} --out /kaggle/working/types_test.jsonl 2>&1 | grep -v 'it/s'")
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split test --langs ami,tsu,eve,ckb,jya --draft preds/pg_zs_test.jsonl "
   f"{common} --out /kaggle/working/llm_sent_test.jsonl 2>&1 | grep -v 'it/s'")
sh("ls -la /kaggle/working")
# contrastive: Even/Mukri with synthetic in-context examples (cannot be evaluated honestly on dev)
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split test --langs eve,ckb --draft preds/pg_zs_test.jsonl --synthetic 8 "
   f"{common} --out /kaggle/working/llm_sent_test_syn.jsonl 2>&1 | grep -v 'it/s'")
sh("ls -la /kaggle/working")
