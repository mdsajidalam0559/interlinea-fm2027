# Kaggle: leak-free card ablation for LLM sentence/type modes on new-language dev (LOO references).
import glob, os, shutil, subprocess, sys
MODEL = os.environ.get("LLM", "Qwen/Qwen3-32B-AWQ")
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
common = f"--backend vllm --model {MODEL} --tp 2"
for name, cards in [("generic", "fm27/cards_generic"), ("nocard", "/nonexistent")]:
    env = f"FM27_CARDS={cards}"
    sh(f"{env} {sys.executable} fm27/llm_gloss.py --mode sentence --split dev --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl "
       f"{common} --out /kaggle/working/llm_sent_dev_{name}.jsonl 2>&1 | grep -v 'it/s' | grep -vi warn")
    sh(f"{env} {sys.executable} fm27/llm_types.py --split dev --langs ami,tsu --drafts preds/pg_zs_dev.jsonl {common} "
       f"--out /kaggle/working/types_dev_{name}.jsonl 2>&1 | grep -v 'it/s' | grep -vi warn")
