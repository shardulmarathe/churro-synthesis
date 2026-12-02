"""Train one comparison arm (LoRA on churro-3B) and evaluate it on the real TranscriboQuest test, on Modal.

This runs train/PLAN.md. Each call is one arm in one A100 container:
- "base": no training; evaluates base churro-3B on the same GPU type as the trained arms, which
  the scorer's GPU-parity rule requires;
- "real": LoRA on train/sets/real_lines.jsonl;
- "synth": LoRA on real_lines + synth_pages.
Training is the OVAL kit's train_lora.py recipe:
- LoRA r=32, alpha 64, dropout 0.05, on q/k/v/o/gate/up/down of the language model;
- AdamW lr 2e-4, cosine schedule, 5% warmup, grad accumulation 4, clip 1.0;
- loss on assistant tokens only;
- the kit's photometric/scale augmentation;
- ONE pass, seed 0.
Evaluation uses churro's native system prompt, greedy decoding, repetition_penalty 1.05, on
the 442 real line crops (max 400 new tokens) and the 9 real pages (max 5000). The LoRA is
merged for speed. It returns raw predictions; scoring happens locally with eval/ (CPU).

Uses train/modal_keys.py (FRESH1/FRESH2 only). Costs are logged in train/COSTS.md.

GOTCHA: the image is pinned (torch 2.5.1, transformers 4.51.3, peft 0.15.2) and every arm uses the
same GPU SKU, so arms differ only in training data.
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
MODEL = "stanford-oval/churro-3B"
SYSTEM = "Transcribe the entirety of this historical document to XML format."
GPU = "A100-40GB"

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate==1.6.0", "peft==0.15.2", "pillow"))
app = modal.App("churro-synthesis-arms")
# GOTCHA: results are written to this Volume AS THEY ARE PRODUCED (adapter after training, predictions
# every 25 items), not returned only at the end. The first line baseline (2026-12-01) hit its timeout
# and lost all 442 outputs because it saved nothing until the end.
vol = modal.Volume.from_name("churro-synthesis-runs", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=3 * 60 * 60, volumes={"/runs": vol})
def arm(name, train_rows, eval_rows, seed=0, tag="run"):
    """Train (unless name == 'base') then generate on eval rows; return predictions and timings.

    train_rows / eval_rows: lists of dicts with 'id', 'jpg' (bytes), 'target' (train only), 'max_new' (eval).
    """
    import math
    import random
    import torch
    from PIL import Image, ImageEnhance
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
    random.seed(seed); torch.manual_seed(seed)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL, min_pixels=256 * 28 * 28, max_pixels=3072 * 28 * 28)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    info = {"arm": name, "gpu": torch.cuda.get_device_name(0), "load_s": round(time.time() - t0, 1), "seed": seed}

    def msgs():
        return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": [{"type": "image"}]}]

    if name != "base":
        from peft import LoraConfig, get_peft_model
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05,
            target_modules=r".*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                           r"|.*model\.layers.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))

        def augment(img):
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))
            s = random.uniform(0.9, 1.1)
            return img.resize((max(28, round(img.width * s)), max(28, round(img.height * s))), Image.BICUBIC)

        def encode(r):
            img = augment(Image.open(io.BytesIO(r["jpg"])).convert("RGB"))
            prompt = proc.apply_chat_template(msgs(), add_generation_prompt=True)
            enc = proc(text=[prompt + r["target"] + "<|im_end|>\n"], images=[img], return_tensors="pt")
            n_prompt = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
            labels = enc["input_ids"].clone()
            labels[:, :n_prompt] = -100
            enc["labels"] = labels
            return {k: v.cuda() for k, v in enc.items()}

        accum = 4
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
        steps = math.ceil(len(train_rows) / accum)
        sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
        order = train_rows[:]
        random.shuffle(order)
        model.train()
        t1, run, losses = time.time(), 0.0, []
        for i, r in enumerate(order):
            loss = model(**encode(r)).loss / accum
            loss.backward()
            run += loss.item() * accum
            if (i + 1) % accum == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if (i + 1) % 100 == 0:
                losses.append(round(run / 100, 4)); print(f"{name}: {i + 1}/{len(order)} loss {run / 100:.4f}", flush=True); run = 0.0
        info.update({"train_examples": len(order), "updates": steps, "train_s": round(time.time() - t1, 1), "loss_every_100": losses})
        import os
        os.makedirs(f"/runs/{tag}/{name}", exist_ok=True)
        model.save_pretrained(f"/runs/{tag}/{name}/adapter")
        vol.commit()
        model = model.merge_and_unload()
        model.gradient_checkpointing_disable()
    model.eval()
    import os
    os.makedirs(f"/runs/{tag}/{name}", exist_ok=True)
    open(f"/runs/{tag}/{name}/info.json", "w").write(json.dumps(info))
    pf = open(f"/runs/{tag}/{name}/preds.jsonl", "w")
    preds, t2 = [], time.time()
    # GOTCHA: line items are generated 16 at a time (left padding). One at a time took ~20 s per line on
    # an A100 (base output often runs to the 400-token cap, smoke test 2026-12-01). Pages stay batch 1.
    proc.tokenizer.padding_side = "left"
    prompt = proc.apply_chat_template(msgs(), add_generation_prompt=True)
    batches, cur = [], []
    for r in eval_rows:
        if r["max_new"] > 1000:
            batches.append([r])
        else:
            cur.append(r)
            if len(cur) == 16:
                batches.append(cur); cur = []
    if cur:
        batches.append(cur)
    for b in batches:
        imgs = [Image.open(io.BytesIO(r["jpg"])).convert("RGB") for r in b]
        inp = proc(text=[prompt] * len(b), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max(r["max_new"] for r in b), do_sample=False, repetition_penalty=1.05)
        n_in = inp["input_ids"].shape[1]
        for r, g in zip(b, gen):
            new = g[n_in:]
            n_tok = int((new != proc.tokenizer.pad_token_id).sum())
            preds.append({"id": r["id"], "pred": proc.decode(new, skip_special_tokens=True), "native_xml": True,
                          "gpu": info["gpu"], "finish": "length" if n_tok >= r["max_new"] else "stop"})
            pf.write(json.dumps(preds[-1], ensure_ascii=False) + "\n")
        pf.flush(); vol.commit()
    info["eval_s"] = round(time.time() - t2, 1)
    pf.close()
    open(f"/runs/{tag}/{name}/info.json", "w").write(json.dumps(info))
    vol.commit()
    return {"info": info, "preds": preds}


def rows_from(jsonl, with_target, max_new=None):
    """Load example/eval rows from a repo-relative JSONL, attaching image bytes."""
    out = []
    for l in open(ROOT / jsonl, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        rid = r.get("id") or "page/" + r["page"]  # pages.jsonl rows carry "page", not "id"
        row = {"id": rid, "jpg": (ROOT / r["image"]).read_bytes()}
        if with_target:
            row["target"] = r["target"]
        if max_new:
            row["max_new"] = max_new
        out.append(row)
    return out


def main():
    """CLI: run --arms (base,real,synth) in parallel containers; save predictions under train/runs/<tag>/."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base,real,synth")
    ap.add_argument("--key", default="FRESH1")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true", help="8 train rows + 4 eval rows: catch setup errors cheaply")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "train"))
    import modal_keys
    ws = modal_keys.use_key(a.key)
    real = rows_from("train/sets/real_lines.jsonl", True)
    synth = rows_from("train/sets/synth_pages.jsonl", True)
    ev = rows_from("data/raw/tq2025_test/refs.jsonl", False, 400) + rows_from("data/raw/tq2025_test/pages_one_per_book.jsonl", False, 5000)
    sets = {"base": [], "real": real, "synth": real + synth}
    if a.smoke:
        sets = {k: v[:6] + synth[:2] if k == "synth" else v[:8] for k, v in sets.items()}
        ev = ev[:3] + ev[-1:]
    arms = a.arms.split(",")
    print(f"workspace {ws} ({a.key}); GPU {GPU}; arms {arms}; train sizes "
          f"{ {k: len(sets[k]) for k in arms} }; eval {len(ev)}", flush=True)
    od = ROOT / "train" / "runs" / a.tag
    od.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with app.run():
        calls = {k: arm.spawn(k, sets[k], ev, 0, a.tag) for k in arms}
        for k, c in calls.items():
            try:
                res = c.get()
                print(json.dumps(res["info"]), flush=True)
            except Exception as ex:  # timeout or crash: whatever reached the Volume is still recovered below
                print(f"arm {k} FAILED: {type(ex).__name__}: {ex}", flush=True)
            for fn in ("preds.jsonl", "info.json"):
                try:
                    data = b"".join(vol.read_file(f"{a.tag}/{k}/{fn}"))
                    (od / f"{k}.{fn}").write_bytes(data)
                except Exception as ex:
                    print(f"arm {k}: no {fn} on volume ({type(ex).__name__})", flush=True)
            print(f"arm {k} saved; local wall {round(time.time() - t, 1)} s", flush=True)


if __name__ == "__main__":
    main()
