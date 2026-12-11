"""Fine-tune a PolyGloss ByT5 checkpoint on FM2027 data (joint segmentation+gloss, interleaved format).

Single GPU:   python fm27/finetune_polygloss.py --out ckpt/pg_ft
Two GPUs:     torchrun --nproc_per_node 2 fm27/finetune_polygloss.py --out ckpt/pg_ft

Design notes
  * Plain PyTorch loop (the upstream trainer has a gradient-accumulation bug).
  * Token-budget batches sorted by length -> little padding waste on byte sequences.
  * --amp fp16 for T4 tensor cores; non-finite losses/grads skip the step instead of poisoning weights.
  * Per-language caps / upsampling so Ainu doesn't dominate and tiny new-language sets count.
  * Time-aware: stops and saves before --max_minutes.
"""

import argparse
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from collections import Counter, defaultdict

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, T5ForConditionalGeneration

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from polygloss_infer import PG_LANG_NAME, make_prompt, parse_interleaved  # noqa: E402

BOUNDARY = re.compile(r"[-=]")
PUNCT_ONLY = re.compile(r"^[^\w]+$")


def word_list(s):
    # mirror glossing.gloss_string_to_word_glosses: drop pure-punctuation tokens (unless they contain ' or -)
    return [w for w in s.split() if not (PUNCT_ONLY.match(w) and not any(c in w for c in "'-"))]


def interleave(seg, gloss):
    """PolyGloss create_interleaved_segments; returns None on misalignment."""
    sw, gw = word_list(seg), word_list(gloss)
    if len(sw) != len(gw):
        return None
    out = []
    for s, g in zip(sw, gw):
        ss, gg = BOUNDARY.split(s), BOUNDARY.split(g)
        if len(ss) != len(gg):
            return None
        divs = BOUNDARY.findall(g) + [""]
        out.append("".join(f"{a}({b}){d}" for a, b, d in zip(gg, ss, divs)))
    return " ".join(out)


def build_examples(rows, rng, translation_dropout=0.0):
    ex, stats = [], Counter()
    for r in rows:
        lang = PG_LANG_NAME.get(r["lang"], r["language"])
        trans = r["translation"]
        if trans and translation_dropout and rng.random() < translation_dropout:
            trans = ""
        label = interleave(r["segmentation"], r["glosses"]) if r["segmentation"] else None
        if label:
            ex.append((make_prompt(r["transcription"], trans, lang, task="t2sg"), label, r["lang"]))
            stats["t2sg"] += 1
        else:
            ex.append((make_prompt(r["transcription"], trans, lang, task="t2g"), " ".join(r["glosses"].split()), r["lang"]))
            stats["t2g"] += 1
    return ex, stats


def sample_rows(train, caps, upsample, rng):
    by = defaultdict(list)
    for r in train:
        by[r["lang"]].append(r)
    out = []
    for lang, rows in by.items():
        rows = rows[:]
        rng.shuffle(rows)
        if lang in caps:
            rows = rows[:caps[lang]]
        out += rows * upsample.get(lang, 1)
    rng.shuffle(out)
    return out


def token_batches(enc, max_tokens, rng):
    """enc: list of (input_ids, labels, lang). Batches by padded token budget (in+out)."""
    idx = sorted(range(len(enc)), key=lambda i: len(enc[i][0]) + len(enc[i][1]))
    batches, cur, cur_max = [], [], 0
    for i in idx:
        L = len(enc[i][0]) + len(enc[i][1])
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(enc, idx, pad_id, device):
    ins = [enc[i][0] for i in idx]
    labs = [enc[i][1] for i in idx]
    mi, ml = max(map(len, ins)), max(map(len, labs))
    input_ids = torch.full((len(idx), mi), pad_id, dtype=torch.long)
    attn = torch.zeros((len(idx), mi), dtype=torch.long)
    labels = torch.full((len(idx), ml), -100, dtype=torch.long)
    for k, (a, b) in enumerate(zip(ins, labs)):
        input_ids[k, :len(a)] = torch.tensor(a)
        attn[k, :len(a)] = 1
        labels[k, :len(b)] = torch.tensor(b)
    return input_ids.to(device), attn.to(device), labels.to(device)


@torch.no_grad()
def evaluate_dev(model, tok, dev, device, bs=16, max_rows=None, amp_dtype=None):
    from evaluate import report
    model.eval()
    rows = dev if not max_rows else dev[:max_rows]
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["transcription"]))
    preds = [None] * len(rows)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        prompts = [make_prompt(rows[i]["transcription"], rows[i]["translation"],
                               PG_LANG_NAME.get(rows[i]["lang"], rows[i]["language"])) for i in idx]
        e = tok(prompts, return_tensors="pt", padding=True).to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.generate(**e, max_new_tokens=min(1024, int(e["input_ids"].shape[1] * 2.5) + 64), num_beams=1)
        for j, i in enumerate(idx):
            g, s = parse_interleaved(tok.decode(out[j], skip_special_tokens=True).strip())
            preds[i] = {"id": rows[i]["id"], "glosses": g or "???", "segmentation": s}
    model.train()
    res = report(preds, rows, quiet=True)
    return res, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lecslab/polygloss-byt5-interleaved-2025-12-28")
    ap.add_argument("--train", default=str(ROOT / "data/train.jsonl"))
    ap.add_argument("--dev", default=str(ROOT / "data/dev.jsonl"))
    ap.add_argument("--extra_train", default="", help="comma list of JSONL files appended to train (e.g. dev for final)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_tokens", type=int, default=6000, help="padded (in+out) tokens per micro-batch per GPU")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--amp", default="fp16", choices=["fp16", "bf16", "none"])
    ap.add_argument("--max_in", type=int, default=1024)
    ap.add_argument("--max_out", type=int, default=1024)
    ap.add_argument("--caps", default="ain:2500,jya:2500", help="lang:max_rows")
    ap.add_argument("--upsample", default="git:4", help="lang:factor")
    ap.add_argument("--translation_dropout", type=float, default=0.1)
    ap.add_argument("--drop_glosslm_langs", default="", help="comma langs whose GlossLM rows are dropped (conflicting conventions)")
    ap.add_argument("--eval_every", type=int, default=0, help="optimizer steps; 0 = once per epoch")
    ap.add_argument("--eval_cap_per_lang", type=int, default=150, help="dev rows per language for in-training eval")
    ap.add_argument("--random_tiny", action="store_true", help="smoke test: tiny randomly initialised T5")
    ap.add_argument("--max_minutes", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--weights_dtype", default="fp32", choices=["fp32", "bf16"], help="bf16 weights for small-GPU LoRA")
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank (0 = full fine-tuning)")
    ap.add_argument("--init_adapter", default="", help="continue training an existing LoRA adapter dir")
    a = ap.parse_args()

    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if ddp:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    main_proc = rank == 0
    log = (lambda *x: print(*x, flush=True)) if main_proc else (lambda *x: None)
    t_start = time.time()

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    train = load(a.train)
    for p in filter(None, a.extra_train.split(",")):
        train += load(p)
    dev = load(a.dev)
    if a.eval_cap_per_lang:
        seen = Counter()
        dev = [r for r in dev if (seen.update([r["lang"]]) or seen[r["lang"]] <= a.eval_cap_per_lang)]
    parse_map = lambda s: {k: int(v) for k, v in (x.split(":") for x in s.split(",") if x)}
    drop = set(filter(None, a.drop_glosslm_langs.split(",")))
    if drop:
        n0 = len(train)
        train = [r for r in train if not (r["lang"] in drop and r.get("source", "").startswith("glosslm"))]
        log(f"dropped {n0 - len(train)} GlossLM rows for {sorted(drop)}")
    rows = sample_rows(train, parse_map(a.caps), parse_map(a.upsample), rng)
    examples, stats = build_examples(rows, rng, a.translation_dropout)
    log(f"examples {len(examples)} {dict(stats)}  per-lang {dict(Counter(e[2] for e in examples))}")

    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
    enc = []
    for p, l, lang in examples:
        ii = tok(p, truncation=True, max_length=a.max_in)["input_ids"]
        ll = tok(l, truncation=True, max_length=a.max_out)["input_ids"]
        enc.append((ii, ll, lang))

    if a.random_tiny:
        from transformers import T5Config
        cfg = T5Config(vocab_size=len(tok), d_model=64, d_ff=128, d_kv=16, num_heads=4, num_layers=2,
                       num_decoder_layers=2, feed_forward_proj="gated-gelu", decoder_start_token_id=0,
                       pad_token_id=0, eos_token_id=1)
        model = T5ForConditionalGeneration(cfg).to(device)
    else:
        wdt = torch.bfloat16 if a.weights_dtype == "bf16" else torch.float32
        model = T5ForConditionalGeneration.from_pretrained(a.model, torch_dtype=wdt).to(device)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if a.lora or a.init_adapter:
        from peft import LoraConfig, PeftModel, get_peft_model
        if a.grad_ckpt:
            model.enable_input_require_grads()
        if a.init_adapter:
            model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.05,
                                                     target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
                                                     task_type="SEQ_2_SEQ_LM"))
        if main_proc:
            model.print_trainable_parameters()
    model.train()
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], gradient_as_bucket_view=True)
    core = model.module if ddp else model

    params = [p for p in model.parameters() if p.requires_grad]
    if a.lora or a.init_adapter:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    else:
        from transformers.optimization import Adafactor
        opt = Adafactor(params, lr=a.lr, scale_parameter=False, relative_step=False, warmup_init=False,
                        clip_threshold=1.0)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[a.amp]
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16")

    batches_per_epoch = math.ceil(len(token_batches(enc, a.max_tokens, rng)) / world)
    total_steps = int(batches_per_epoch * a.epochs / a.accum)
    warmup = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps))))))
    eval_every = a.eval_every or max(1, total_steps // max(1, int(math.ceil(a.epochs))))
    log(f"batches/epoch/gpu {batches_per_epoch}  optimizer steps {total_steps}  eval every {eval_every}")

    out = pathlib.Path(a.out)
    best = float("inf")
    step, micro, skipped = 0, 0, 0
    run_loss, run_n = 0.0, 0
    history = []
    done = False
    epoch = 0
    while not done:
        batches = token_batches(enc, a.max_tokens, random.Random(a.seed + epoch))
        batches = batches[rank::world][:batches_per_epoch]
        for b in batches:
            input_ids, attn, labels = collate(enc, b, tok.pad_token_id, device)
            sync = (micro + 1) % a.accum == 0
            ctx = model.no_sync() if (ddp and not sync) else torch.enable_grad()
            with ctx:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
                scaler.scale(loss / a.accum).backward()
            run_loss += loss.item() if torch.isfinite(loss) else 0.0
            run_n += 1
            micro += 1
            if not sync:
                continue
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn):
                scaler.step(opt)
            else:
                skipped += 1
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if step >= 60 and skipped > 0.5 * (step + 1):
                log(f"ABORT: {skipped} of {step + 1} steps non-finite under amp={a.amp}")
                sys.exit(3)
            sched.step()
            step += 1
            elapsed = (time.time() - t_start) / 60
            if step % 20 == 0:
                log(f"step {step}/{total_steps} loss {run_loss / max(1, run_n):.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"skipped {skipped} scale {scaler.get_scale():.0f} {elapsed:.1f}min")
                run_loss, run_n = 0.0, 0
            time_up = elapsed > a.max_minutes
            if step % eval_every == 0 or step >= total_steps or time_up:
                if main_proc:
                    res, preds = evaluate_dev(core, tok, dev, device, amp_dtype=amp_dtype)
                    score = (res.get("AVG_existing", {}).get("MER", 1) + res.get("AVG_new", {}).get("MER", 1)) / 2
                    history.append({"step": step, "score": score,
                                    **{k: round(v["MER"], 4) for k, v in res.items()}})
                    log("EVAL", json.dumps(history[-1]))
                    if score < best:
                        best = score
                        core.save_pretrained(out / "best", safe_serialization=True)
                        tok.save_pretrained(out / "best")
                        with open(out / "best" / "dev_preds.jsonl", "w", encoding="utf-8") as f:
                            for p in preds:
                                f.write(json.dumps(p, ensure_ascii=False) + "\n")
                        log(f"saved best ({best:.4f})")
                    json.dump(history, open(out / "history.json", "w"), indent=1)
                if ddp:
                    dist.barrier()
            if step >= total_steps or time_up:
                done = True
                break
        epoch += 1
    if main_proc:
        core.save_pretrained(out / "last", safe_serialization=True)
        tok.save_pretrained(out / "last")
        log(f"finished: steps {step}, skipped {skipped}, best {best:.4f}, {(time.time() - t_start) / 60:.1f} min")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
