# Kaggle: split-half LLM evaluation (auto-built card from half A, scored on half B) for ami/tsu/eve/ckb.
import glob, os, shutil, subprocess, sys
src = os.path.dirname(glob.glob("/kaggle/input/**/fm27/splithalf.py", recursive=True)[0])
work = "/kaggle/working/fm"
shutil.copytree(os.path.dirname(src), work, dirs_exist_ok=True)
os.chdir(work)
sh = lambda c: (print("+", c, flush=True), subprocess.run(c, shell=True))
sh(f"{sys.executable} -m pip install -q -U vllm glossing regex scikit-learn 2>&1 | tail -3")
sh(f"{sys.executable} fm27/splithalf.py llm --backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2 --conds generic,generic+auto 2>&1 | grep -v 'it/s' | grep -vi warn")
sh("cp preds/splithalf_llm_*.jsonl /kaggle/working/ 2>/dev/null; ls -la /kaggle/working")
