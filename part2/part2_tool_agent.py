"""Part 2: a minimal tool-calling agent, LoRA-finetuned to call tools (Qwen2.5-0.5B-Instruct).

Pipeline:
  1. data      build train / val / test requests from templates (agent_core.py); test uses unseen phrasings
  2. baseline  evaluate the untouched model in the agent loop, with the default prompt ("base") and with a
               stronger hand-written system prompt ("base_prompted", for the prompt-only question in Step 4)
  3. train     LoRA-finetune with the loss on the assistant turns only (tool calls and final answers)
  4. eval      evaluate the LoRA model ("lora") in the same agent loop on the same test set
  5. analyze   metrics table, per-category success, failure categories (analyze_failures.py)

Usage:
  python part2_tool_agent.py --gpu 0 --quick      # smoke test of the whole pipeline (~5 min)
  python part2_tool_agent.py --gpu 0              # full run (~20-30 min on a T4)
  python part2_tool_agent.py --stage analyze      # rebuild the tables from saved predictions (no GPU)
Finished stages are cached under the output dir (predictions, adapter), so rerunning the same command resumes.
The functions are also imported by part2_tool_agent.ipynb.
"""
import os
import sys

if __name__ == "__main__" and "--gpu" in sys.argv:  # pick the GPU before torch is imported
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field

import agent_core as core

HERE = os.path.dirname(os.path.abspath(__file__))

# ================================================================================================================
# 1. Config
# ================================================================================================================
SYSTEM_PROMPTED = (
    "You are a helpful assistant with access to tools. Follow these rules.\n"
    "1. Call a tool only when the request needs live or store data (weather, prices), arithmetic, or a unit "
    "conversion. For greetings, general knowledge, writing or definitions, answer directly without any tool.\n"
    "2. Never guess the weather or a price: always look it up.\n"
    "3. To call a tool, reply with only <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>, using exactly "
    "the argument names in the tool's schema.\n"
    "4. If a request needs two steps (for example a price times a quantity, or a temperature in Fahrenheit), call "
    "the tools one after another, using the first result in the second call.\n"
    "5. After you receive the tool results, answer in one short sentence that states the values the tools returned."
)
ARM_SYSTEM = {"base": None, "base_prompted": SYSTEM_PROMPTED, "lora": None}  # LoRA is trained without a system prompt


@dataclass
class Config:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    data_seed: int = 42                 # fixes the generated dataset
    seed: int = 42                      # training seed
    # LoRA
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                                          "gate_proj", "up_proj", "down_proj"])
    # training
    lr: float = 2e-4
    epochs: int = 2
    batch_size: int = 8
    warmup_frac: float = 0.05
    max_len: int = 1024
    precision: str = "fp16"             # fp16 autocast + fp32 master weights (the T4 has no bf16)
    # agent / evaluation
    max_steps: int = 4                  # model generations per request (a two-step request needs 3)
    max_new_tokens: int = 256
    eval_batch_size: int = 16
    out_dir: str = os.path.join(HERE, "outputs", "part2_tool_agent")
    quick: bool = False


def quick_sizes():
    return {"train": {c: 10 for c in core.N_TRAIN}, "val": {c: 2 for c in core.N_VAL},
            "test": {c: 4 for c in core.N_TEST}}


# ================================================================================================================
# 2. Model
# ================================================================================================================
def _torch():
    import torch
    return torch


def autocast_ctx(cfg):
    torch = _torch()
    if cfg.precision == "fp32" or not torch.cuda.is_available():
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.float16 if cfg.precision == "fp16" else torch.bfloat16)


def load_model(cfg, adapter_dir=None):
    """Base model in fp32 (fp16 autocast at run time). With adapter_dir, loads the trained LoRA on top."""
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    tok.padding_side = "left"           # left padding for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    import transformers
    # fp32 master weights. transformers >= 5 loads in the checkpoint dtype (bf16) by default; 4.x defaults to fp32
    # and only knows the old `torch_dtype` name.
    kw = {"dtype": torch.float32} if int(transformers.__version__.split(".")[0]) >= 5 else {}
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kw).to("cuda" if torch.cuda.is_available() else "cpu")
    gc = model.generation_config        # greedy decoding; clear the sampling defaults to avoid warnings
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k, gc.repetition_penalty = False, None, None, None, 1.0
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return tok, model


def render(tok, messages, add_generation_prompt):
    return tok.apply_chat_template(messages, tools=core.TOOL_SCHEMAS, tokenize=False,
                                   add_generation_prompt=add_generation_prompt)


# ================================================================================================================
# 3. Agent loop: generate -> parse tool calls -> execute -> feed results back -> stop on a plain-text answer
# ================================================================================================================
def _decode(tok, ids):
    text = tok.decode(ids, skip_special_tokens=False)
    for stop in ["<|im_end|>", "<|endoftext|>", tok.eos_token or "", tok.pad_token or ""]:
        if stop and stop in text:
            text = text.split(stop)[0]
    return text.strip()


def run_agent(tok, model, requests, cfg, system=None):
    """Run the agent loop on a list of user requests, batched across requests. Returns one trace per request."""
    torch = _torch()
    states = []
    for req in requests:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": req}]
        states.append({"messages": msgs, "turns": [], "final": None, "done": False, "hit_max_steps": False})
    for _ in range(cfg.max_steps):
        active = [s for s in states if not s["done"]]
        for i in range(0, len(active), cfg.eval_batch_size):
            chunk = active[i:i + cfg.eval_batch_size]
            prompts = [render(tok, s["messages"], add_generation_prompt=True) for s in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad(), autocast_ctx(cfg):
                out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for s, ids in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
                text = _decode(tok, ids)
                p = core.parse_response(text)
                turn = {"raw": text, "calls": p["calls"], "malformed": p["malformed"], "results": []}
                s["turns"].append(turn)
                if not p["calls"]:  # plain-text (or unparseable) reply ends the episode
                    s["final"], s["done"] = (p["content"] or text), True
                    continue
                s["messages"].append({"role": "assistant", "content": p["content"], "tool_calls": [
                    {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in p["calls"]]})
                for c in p["calls"]:
                    res = core.execute_tool(c["name"], c["arguments"])
                    turn["results"].append(res)
                    s["messages"].append({"role": "tool", "name": c["name"], "content": json.dumps(res)})
    for s in states:
        if not s["done"]:
            s["hit_max_steps"] = True
    return [{"turns": s["turns"], "final": s["final"], "hit_max_steps": s["hit_max_steps"]} for s in states]


def format_trace(request, trace):
    lines = [f"USER: {request}"]
    for t in trace["turns"]:
        lines.append(f"  MODEL: {t['raw']}" + ("   [malformed tool call]" if t["malformed"] else ""))
        for c, r in zip(t["calls"], t["results"]):
            lines.append(f"  TOOL {c['name']}({json.dumps(c['arguments'])}) -> {json.dumps(r)}")
    lines.append(f"  FINAL: {trace['final']}" if not trace["hit_max_steps"] else "  [hit the step limit]")
    return "\n".join(lines)


# ================================================================================================================
# 4. Evaluation
# ================================================================================================================
METRICS = [("call_validity", "valid"), ("call_accuracy", "correct"), ("abstention", "abstained"),
           ("task_success", "success")]


def summarize(preds):
    """Main metrics (each over the requests it applies to) and per-category task success."""
    def rate(key, rows):
        vals = [p["score"][key] for p in rows if p["score"][key] is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)
    out = {name: rate(key, preds)[0] for name, key in METRICS}
    out["first_call_accuracy"] = rate("first_correct", preds)[0]
    out["n"] = len(preds)
    cats = sorted({p["category"] for p in preds})
    out["success_by_category"] = {c: rate("success", [p for p in preds if p["category"] == c])[0] for c in cats}
    return out


def evaluate_arm(arm, tok, model, test, cfg, force=False):
    """Run (or load cached) predictions for one arm and return (preds, summary)."""
    path = os.path.join(cfg.out_dir, f"preds_{arm}.jsonl")
    if os.path.exists(path) and not force:
        print(f"[{arm}] cached -> {path}")
        preds = core.load_jsonl(path)
    else:
        t0 = time.time()
        traces = run_agent(tok, model, [ex["request"] for ex in test], cfg, system=ARM_SYSTEM[arm])
        preds = []
        for ex, tr in zip(test, traces):
            preds.append({"id": ex["id"], "category": ex["category"], "request": ex["request"],
                          "expected_calls": ex["expected_calls"], "checks": ex["checks"],
                          "reference": ex["reference"], "trace": tr, "score": core.score_example(ex, tr)})
        core.save_jsonl(preds, path)
        print(f"[{arm}] evaluated {len(preds)} requests in {(time.time() - t0) / 60:.1f} min -> {path}")
    s = summarize(preds)
    print(f"[{arm}] " + "  ".join(f"{k} {100 * s[k]:.1f}" for k, _ in METRICS))
    return preds, s


# ================================================================================================================
# 5. LoRA training (loss on assistant turns only)
# ================================================================================================================
def build_features(tok, messages, max_len):
    """Token ids and labels for one conversation; labels are -100 everywhere except the assistant turns.

    Each assistant turn i is located by rendering messages[:i] with the generation prompt (everything the model
    sees before it speaks) and messages[:i+1]: the difference is exactly the text the model must produce,
    including the closing <|im_end|>. Rendering in pieces this way works for any chat template whose earlier turns
    do not change when later turns are added (true for Qwen2.5)."""
    ids, labels, done = [], [], ""
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = render(tok, messages[:i], add_generation_prompt=True)
        full = render(tok, messages[:i + 1], add_generation_prompt=False)
        assert prefix.startswith(done) and full.startswith(prefix), "chat template is not prefix-stable"
        ctx = tok(prefix[len(done):], add_special_tokens=False)["input_ids"]
        tgt = tok(full[len(prefix):], add_special_tokens=False)["input_ids"]
        ids += ctx + tgt
        labels += [-100] * len(ctx) + tgt
        done = full
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": labels}


def _batches(feats, batch_size, pad_id, rng=None):
    torch = _torch()
    order = list(range(len(feats)))
    if rng is not None:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [feats[j] for j in order[i:i + batch_size]]
        L = max(len(f["input_ids"]) for f in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, f in enumerate(chunk):  # right padding for training
            n = len(f["input_ids"])
            ids[k, :n] = torch.tensor(f["input_ids"])
            lab[k, :n] = torch.tensor(f["labels"])
            att[k, :n] = 1
        yield {"input_ids": ids, "labels": lab, "attention_mask": att}


def _mean_loss(model, feats, cfg, pad_id):
    torch = _torch()
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in _batches(feats, cfg.batch_size, pad_id):
            b = {k: v.to(model.device) for k, v in b.items()}
            with autocast_ctx(cfg):
                loss = model(**b).loss
            ntok = int((b["labels"][:, 1:] != -100).sum())
            tot, n = tot + float(loss) * ntok, n + ntok
    model.train()
    return tot / max(n, 1)


def train_lora(tok, model, train, val, cfg):
    """LoRA-finetune `model` in place on the train conversations. Saves the adapter and a training log."""
    torch = _torch()
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    set_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    feats = [f for f in (build_features(tok, ex["messages"], cfg.max_len) for ex in train) if f]
    vfeats = [f for f in (build_features(tok, ex["messages"], cfg.max_len) for ex in val) if f]
    n_lab = sum(sum(l != -100 for l in f["labels"]) for f in feats)
    n_tok = sum(len(f["input_ids"]) for f in feats)
    print(f"train: {len(feats)}/{len(train)} conversations (dropped {len(train) - len(feats)} > {cfg.max_len} tokens), "
          f"{n_tok} tokens, {n_lab} in the loss ({100 * n_lab / n_tok:.1f}%); val: {len(vfeats)}")

    model = get_peft_model(model, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                                             target_modules=cfg.target_modules, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(feats) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    warm = max(1, int(cfg.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.precision == "fp16"))

    log = {"config": asdict(cfg), "n_train": len(feats), "n_val": len(vfeats), "steps": total,
           "train_loss": [], "val_loss": [{"step": 0, "loss": _mean_loss(model, vfeats, cfg, tok.pad_token_id)}]}
    print(f"step 0  val loss {log['val_loss'][0]['loss']:.4f}")
    model.train()
    t0, step = time.time(), 0
    for epoch in range(cfg.epochs):
        for b in _batches(feats, cfg.batch_size, tok.pad_token_id, rng):
            b = {k: v.to(model.device) for k, v in b.items()}
            with autocast_ctx(cfg):
                loss = model(**b).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            log["train_loss"].append({"step": step, "loss": float(loss)})
            if step % 10 == 0 or step == total:
                print(f"epoch {epoch + 1} step {step}/{total}  loss {float(loss):.4f}  lr {sched.get_last_lr()[0]:.2e}")
        vl = _mean_loss(model, vfeats, cfg, tok.pad_token_id)
        log["val_loss"].append({"step": step, "loss": vl})
        print(f"end of epoch {epoch + 1}: val loss {vl:.4f}")
    log["train_min"] = (time.time() - t0) / 60
    model.eval()
    adapter_dir = os.path.join(cfg.out_dir, "lora_adapter")
    model.save_pretrained(adapter_dir)
    with open(os.path.join(cfg.out_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    plot_loss(log, os.path.join(cfg.out_dir, "loss_curve.png"))
    print(f"trained in {log['train_min']:.1f} min; adapter -> {adapter_dir}")
    return model, log


def plot_loss(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3))
    tr = log["train_loss"]
    w = 5  # moving average over 5 steps
    sm = [sum(x["loss"] for x in tr[max(0, i - w + 1):i + 1]) / len(tr[max(0, i - w + 1):i + 1]) for i in range(len(tr))]
    ax.plot([x["step"] for x in tr], sm, label="train (5-step avg)")
    ax.plot([x["step"] for x in log["val_loss"]], [x["loss"] for x in log["val_loss"]], "o-", label="val")
    ax.set_xlabel("step"); ax.set_ylabel("loss (assistant tokens)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ================================================================================================================
# 6. Tables
# ================================================================================================================
def write_tables(summaries, cfg):
    """metrics.csv (the baseline-vs-LoRA table) and success_by_category.csv; returns the table as markdown."""
    import csv
    arms = list(summaries)
    with open(os.path.join(cfg.out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm"] + [m for m, _ in METRICS] + ["first_call_accuracy", "n"])
        for a in arms:
            s = summaries[a]
            w.writerow([a] + [f"{100 * s[m]:.1f}" for m, _ in METRICS] + [f"{100 * s['first_call_accuracy']:.1f}", s["n"]])
    cats = sorted({c for s in summaries.values() for c in s["success_by_category"]})
    with open(os.path.join(cfg.out_dir, "success_by_category.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category"] + arms)
        for c in cats:
            w.writerow([c] + [f"{100 * summaries[a]['success_by_category'].get(c, float('nan')):.1f}" for a in arms])
    md = ["| Metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for m, _ in METRICS + [("first_call_accuracy", None)]:
        md.append(f"| {m} | " + " | ".join(f"{100 * summaries[a][m]:.1f}" for a in arms) + " |")
    md.append("")
    md.append("| Category (task success) | " + " | ".join(arms) + " |")
    md.append("|---|" + "---|" * len(arms))
    for c in cats:
        md.append(f"| {c} | " + " | ".join(f"{100 * summaries[a]['success_by_category'].get(c, float('nan')):.1f}"
                                         for a in arms) + " |")
    return "\n".join(md)


# ================================================================================================================
# 7. Main
# ================================================================================================================
def get_data(cfg):
    """Build the dataset (deterministic from data_seed) and save it under data/ (or the quick out dir)."""
    data = core.build_datasets(seed=cfg.data_seed, sizes=quick_sizes() if cfg.quick else None)
    core.self_check(data)
    data_dir = os.path.join(cfg.out_dir, "data") if cfg.quick else os.path.join(HERE, "data")
    for split, rows in data.items():
        core.save_jsonl(rows, os.path.join(data_dir, f"{split}.jsonl"))
    print("data: " + ", ".join(f"{k} {len(v)}" for k, v in data.items()) + f" -> {data_dir}")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", default="0", help="GPU index (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test of the whole pipeline")
    ap.add_argument("--stage", default="all", choices=["data", "baseline", "train", "eval", "analyze", "all"],
                    help="run only this stage (all = data, baseline, train, eval, analyze)")
    ap.add_argument("--model", default=Config.model_id)
    ap.add_argument("--seed", type=int, default=Config.seed, help="training seed")
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    ap.add_argument("--lr", type=float, default=Config.lr)
    ap.add_argument("--rank", type=int, default=Config.rank)
    ap.add_argument("--precision", default=Config.precision, choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--force", action="store_true", help="recompute cached predictions / retrain")
    a = ap.parse_args()

    cfg = Config(model_id=a.model, seed=a.seed, epochs=a.epochs, lr=a.lr, rank=a.rank, alpha=2 * a.rank,
                 precision=a.precision, quick=a.quick)
    if a.quick:
        cfg.epochs, cfg.out_dir = 1, os.path.join(HERE, "outputs", "part2_tool_agent_quick")
    if a.out_dir:
        cfg.out_dir = a.out_dir
    os.makedirs(cfg.out_dir, exist_ok=True)
    print("outputs ->", cfg.out_dir)

    data = get_data(cfg)
    if a.stage == "data":
        return
    test = data["test"]
    adapter_dir = os.path.join(cfg.out_dir, "lora_adapter")
    arms_done = {}

    if a.stage != "analyze":
        torch = _torch()
        import transformers, peft
        print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
        assert torch.cuda.is_available(), "CUDA not available"
        print("GPU:", torch.cuda.get_device_name(0))
        from transformers import set_seed
        set_seed(cfg.seed)
        tok, model = load_model(cfg)

        if a.stage in ("baseline", "all"):
            for arm in ["base", "base_prompted"]:
                arms_done[arm] = evaluate_arm(arm, tok, model, test, cfg, force=a.force)[1]
        if a.stage in ("train", "eval", "all"):
            if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")) and not a.force:
                print("adapter cached ->", adapter_dir)
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, adapter_dir)
            elif a.stage == "eval":
                sys.exit(f"no adapter at {adapter_dir}; run --stage train first")
            else:
                model, _ = train_lora(tok, model, data["train"], data["val"], cfg)
            if a.stage in ("eval", "all"):
                arms_done["lora"] = evaluate_arm("lora", tok, model, test, cfg, force=a.force)[1]
        if a.stage == "train":
            return

    # analyze: tables from whatever predictions exist
    for arm in ["base", "base_prompted", "lora"]:
        p = os.path.join(cfg.out_dir, f"preds_{arm}.jsonl")
        if arm not in arms_done and os.path.exists(p):
            arms_done[arm] = summarize(core.load_jsonl(p))
    if not arms_done:
        sys.exit("no predictions found; run the baseline / eval stages first")
    print("\n" + write_tables(arms_done, cfg))
    import analyze_failures
    analyze_failures.analyze(cfg.out_dir)


if __name__ == "__main__":
    main()
