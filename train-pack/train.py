#!/usr/bin/env python3
"""Taste-model test-run trainer (shared Kaggle CUDA + AMD ROCm lane).

Pipeline smoke test: 50 samples, QLoRA NF4 (bitsandbytes) if available,
else bf16 LoRA (AMD fallback when bnb won't install on ROCm).
Base: Qwen2.5-7B-Instruct. Completion-only loss (prompt tokens masked).
Trainer: TRL SFTTrainer if importable, else plain transformers Trainer.
Prints a ###SUMMARY_JSON### block at the end for easy parsing.
"""
import argparse, json, os, subprocess, sys, time, traceback

def log(msg):
    print(f"[train.py {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="train JSONL (messages format)")
    p.add_argument("--eval-data", default=None, help="eval JSONL")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--model-source", default="hf", choices=["hf", "modelscope"])
    p.add_argument("--quant", default="auto", choices=["auto", "nf4", "none"])
    p.add_argument("--out", required=True, help="adapter output dir")
    p.add_argument("--max-steps", type=int, default=125)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--eval-n", type=int, default=10)
    p.add_argument("--gen-n", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def snapshot_model(model_id, source):
    """Download model files to a local dir; try the other source on failure."""
    order = [source, "modelscope" if source == "hf" else "hf"]
    for src in order:
        try:
            if src == "modelscope":
                from modelscope import snapshot_download as sd
            else:
                from huggingface_hub import snapshot_download as sd
            log(f"downloading model {model_id} via {src} ...")
            path = sd(model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
            log(f"model ready at {path} (via {src})")
            return path
        except Exception as e:
            log(f"model download via {src} FAILED: {e}")
    raise RuntimeError("model download failed on both sources")

def gpu_snapshot(tag):
    for cmd in (["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"],
                ["rocm-smi", "--showmeminfo", "vram"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
            if out:
                log(f"[gpu {tag}] {' '.join(cmd[:1])}: {out.splitlines()[-1] if out else out}")
                return out
        except Exception:
            pass
    log(f"[gpu {tag}] no nvidia-smi/rocm-smi available")
    return None

def main():
    args = parse_args()
    t0 = time.time()
    summary = {"model": args.model, "quant_requested": args.quant, "data": args.data}
    import torch
    log(f"torch {torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    gpu_snapshot("before-load")

    # ---- quant decision ----
    quant = args.quant
    if quant == "auto":
        try:
            import bitsandbytes  # noqa: F401
            quant = "nf4"
            log(f"bitsandbytes {bitsandbytes.__version__} importable -> NF4")
        except Exception as e:
            quant = "none"
            log(f"bitsandbytes NOT importable ({e}) -> bf16 LoRA (no quant)")
    summary["quant_used"] = quant

    # ---- model files ----
    model_path = snapshot_model(args.model, args.model_source)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    load_kw = dict(torch_dtype=torch.bfloat16, device_map="auto",
                   attn_implementation="sdpa")
    if quant == "nf4":
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    log("loading model ...")
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kw)
    model.config.use_cache = False
    gpu_snapshot("after-load")

    # ---- data: prompt-masked tokenization ----
    def load_jsonl(path):
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

    def encode(rows):
        feats = []
        for r in rows:
            msgs = r["messages"]
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full_text = tok.apply_chat_template(msgs, tokenize=False)
            p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
            f_ids = tok(full_text, add_special_tokens=False)["input_ids"]
            if len(f_ids) > args.max_len:  # left-truncate prompt, keep completion
                keep = args.max_len - (len(f_ids) - len(p_ids))
                p_ids = p_ids[-max(keep, 0):] if keep > 0 else []
                f_ids = (p_ids + f_ids[len(p_ids):])[-args.max_len:]
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            labels = labels[:len(f_ids)]
            feats.append({"input_ids": f_ids, "labels": labels,
                          "attention_mask": [1] * len(f_ids)})
        return feats

    train_rows = load_jsonl(args.data)
    train_feats = encode(train_rows)
    log(f"train rows={len(train_rows)} encoded={len(train_feats)} "
        f"avg_len={sum(len(f['input_ids']) for f in train_feats)/len(train_feats):.0f}")
    eval_feats, eval_rows = [], []
    if args.eval_data:
        eval_rows = load_jsonl(args.eval_data)[:args.eval_n]
        eval_feats = encode(eval_rows)
        log(f"eval rows used={len(eval_feats)}")

    from peft import LoraConfig, get_peft_model
    lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"],
                          task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    from torch.utils.data import Dataset
    class DS(Dataset):
        def __init__(self, feats): self.f = feats
        def __len__(self): return len(self.f)
        def __getitem__(self, i): return self.f[i]

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad] * n)
            labels.append(b["labels"] + [-100] * n)
            attn.append(b["attention_mask"] + [0] * n)
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

    from transformers import Trainer, TrainingArguments
    optim = "paged_adamw_8bit" if quant == "nf4" else "adamw_torch_fused"
    targs = TrainingArguments(
        output_dir=args.out + "/ckpt", per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs,
        max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=4, logging_steps=5, save_strategy="no", bf16=True,
        gradient_checkpointing=True, optim=optim, report_to=[], seed=args.seed,
        label_names=["labels"], dataloader_num_workers=0)
    trainer = None
    trainer_kind = "plain"
    try:
        from trl import SFTTrainer
        trainer = SFTTrainer(model=model, args=targs, train_dataset=DS(train_feats),
                             eval_dataset=DS(eval_feats) if eval_feats else None,
                             data_collator=collate)
        trainer_kind = "trl"
        log("using TRL SFTTrainer")
    except Exception as e:
        log(f"TRL SFTTrainer unavailable ({e}) -> plain Trainer")
        traceback.print_exc()
        trainer = Trainer(model=model, args=targs, train_dataset=DS(train_feats),
                          eval_dataset=DS(eval_feats) if eval_feats else None,
                          data_collator=collate)
    summary["trainer"] = trainer_kind

    log("training starts ...")
    train_result = trainer.train()
    log(f"training done: {train_result.metrics}")
    summary["train_metrics"] = {k: float(v) for k, v in train_result.metrics.items()
                                if isinstance(v, (int, float))}
    gpu_snapshot("after-train")

    # ---- eval loss (manual, path-independent) ----
    eval_loss = None
    if eval_feats:
        model.eval()
        tot, ntok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(eval_feats), 2):
                b = collate(eval_feats[i:i + 2])
                b = {k: v.to(model.device) for k, v in b.items()}
                out = model(**b)
                mask = (b["labels"] != -100)
                tot += out.loss.item() * mask.sum().item()
                ntok += mask.sum().item()
        eval_loss = tot / max(ntok, 1)
        log(f"eval loss (manual, {len(eval_feats)} rows): {eval_loss:.4f}")
    summary["eval_loss"] = eval_loss

    # ---- sample generations ----
    gens = []
    if eval_rows:
        model.config.use_cache = True
        for r in eval_rows[:args.gen_n]:
            prompt = tok.apply_chat_template(r["messages"][:-1], tokenize=False,
                                             add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=200, do_sample=True,
                                     temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
            text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            gens.append({"prompt": prompt[-200:], "gen": text})
            log(f"[gen] prompt...{prompt[-80:]!r} -> {text[:160]!r}")
    summary["generations"] = gens

    # ---- save adapter + versions + vram ----
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    log(f"adapter saved to {args.out}")
    try:
        frz = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                             text=True, timeout=60).stdout
        pkgs = {l.split("==")[0]: l.split("==")[1] for l in frz.splitlines()
                if "==" in l and l.split("==")[0].lower() in
                {"torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate",
                 "datasets", "modelscope", "huggingface-hub"}}
        summary["packages"] = pkgs
    except Exception as e:
        summary["packages"] = {"error": str(e)}
    summary["vram_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    summary["vram_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    summary["wall_time_min"] = round((time.time() - t0) / 60, 1)
    summary["status"] = "OK"
    gpu_snapshot("final")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("###SUMMARY_JSON###")
    print(json.dumps(summary, ensure_ascii=False))
    print("###END_SUMMARY###")

if __name__ == "__main__":
    main()
