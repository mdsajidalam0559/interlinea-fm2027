# Kaggle: LLM (vLLM, Qwen3-32B-AWQ, TP=2 on 2xT4) leave-one-out dev experiments for FM2027.
import glob, os, shutil, subprocess, sys

MODEL = os.environ.get("LLM", "Qwen/Qwen3-32B-AWQ")
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/llm_gloss.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
sh(f"{sys.executable} -c \"import sys,torch,vllm;print(sys.version, torch.__version__, vllm.__version__, torch.cuda.get_device_capability())\"")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
common = f"--backend vllm --model {MODEL} --tp 2"
sh(f"{sys.executable} fm27/llm_types.py --split dev --langs ami,tsu --drafts preds/pg_zs_dev.jsonl {common} "
   f"--out /kaggle/working/types_dev.jsonl 2>&1 | grep -v 'it/s'")
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split dev --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl "
   f"{common} --out /kaggle/working/llm_sent_dev_new.jsonl 2>&1 | grep -v 'it/s'")
sh(f"{sys.executable} fm27/llm_gloss.py --mode sentence --split dev --langs git,lez,ntu,nyb,ain,jya --limit 40 "
   f"--draft preds/pg_zs_dev.jsonl {common} --out /kaggle/working/llm_sent_dev_old.jsonl 2>&1 | grep -v 'it/s'")
print("\n==== COMPOSE: lexicon > PolyGloss", flush=True)
sh(f"{sys.executable} fm27/compose.py --split dev --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl")
print("\n==== COMPOSE: lexicon > LLM types > PolyGloss", flush=True)
sh(f"{sys.executable} fm27/compose.py --split dev --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl --types /kaggle/working/types_dev.jsonl")
print("\n==== COMPOSE: lexicon > LLM types > LLM sentence", flush=True)
sh(f"{sys.executable} fm27/compose.py --split dev --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl --sent /kaggle/working/llm_sent_dev_new.jsonl --types /kaggle/working/types_dev.jsonl")
print("\n==== LLM sentence only (no lexicon override)", flush=True)
sh(f"{sys.executable} fm27/compose.py --split dev --langs ami,tsu,eve,ckb --draft preds/pg_zs_dev.jsonl --sent /kaggle/working/llm_sent_dev_new.jsonl --no_lex")
