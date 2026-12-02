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
- seed 0, ONE pass by default (run1). run2 (train/PLAN.md) passes epochs=3: the cosine schedule
  then spans all 3 epochs, the adapter is saved after each, each epoch is scored on the CATMuS dev
  lines with eval/ (in the container), and the best dev epoch is the one evaluated on the test.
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
# GOTCHA: run1 ran on "A100-40GB". In the run2 smoke test (2026-12-01) Modal silently placed one of two
# "A100-40GB" containers on an A100-SXM4-80GB, which breaks the scorer's same-SKU rule. Requesting
# 80GB directly leaves no larger A100 to be moved to, so run2 pins it and reruns base on 80GB too. Each arm's
# info.json records the actual GPU; check it before comparing arms.
GPU = "A100-80GB"

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate==1.6.0", "peft==0.15.2", "pillow", "numpy<2.3")
         # eval/ is the locked scorer (numpy + stdlib only); used here ONLY to pick the dev epoch.
         .add_local_dir(ROOT / "eval", "/root/eval", ignore=["**/__pycache__/**", "tests/**", "fixtures/**"]))
app = modal.App("churro-synthesis-arms")
# GOTCHA: results are written to this Volume AS THEY ARE PRODUCED (adapter after training, predictions
# every 25 items), not returned only at the end. The first line baseline (2026-12-01) hit its timeout
# and lost all 442 outputs because it saved nothing until the end.
vol = modal.Volume.from_name("churro-synthesis-runs", create_if_missing=True)


# GOTCHA: 5 h, not 3 h: a run2 arm trains 3 epochs, generates ~963 dev lines per epoch and ~1,900
# test items. Estimated about 2-2.5 h for real+synth; a timeout loses only unfinished work (Volume saves).
@app.function(image=image, gpu=GPU, timeout=5 * 60 * 60, volumes={"/runs": vol})
def arm(name, train_rows, eval_rows, seed=0, tag="run", epochs=1, dev_rows=None, resume=False):
    """Train (unless name == 'base') then generate on eval rows; return predictions and timings.

    train_rows / eval_rows / dev_rows: lists of dicts with 'id', 'jpg' (bytes), 'target' (train only),
    'max_new' (eval/dev), and 'ref' (dev only). With dev_rows, every epoch's adapter is scored on dev
    (micro trimmed letter CER, eval/metrics.py) and the lowest-CER epoch is reloaded before the test.
    Writes adapters, dev predictions, info.json and test preds.jsonl to /runs/<tag>/<name>/ as it goes.
    resume=True skips training: it reloads the arm's chosen adapter (info.json chosen_epoch) from the
    Volume and generates only the eval rows not already in preds.jsonl, appending to it.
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
    gpu_now = torch.cuda.get_device_name(0)   # stamped on every prediction (a resumed arm may be a new container)
    info = {"arm": name, "gpu": gpu_now, "load_s": round(time.time() - t0, 1), "seed": seed}

    def msgs():
        return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": [{"type": "image"}]}]

    def load_img(jpg):
        """Decode one eval image; pad it to >= 28 px per side with its own median colour if smaller."""
        img = Image.open(io.BytesIO(jpg)).convert("RGB")
        # GOTCHA: churro's processor raises "height:101 and width:22 must be larger than factor:28" on any
        # side under 28 px, which killed every run2 arm's test at item 840 (CATMuS lat. 13388 #86, a
        # page-number "8" crop, the only such test image). Padding adds paper only, never ink, and is
        # the same for every arm (PLAN.md run2 Amendment A).
        if img.width < 28 or img.height < 28:
            import numpy as np
            c = tuple(int(v) for v in np.median(np.asarray(img).reshape(-1, 3), axis=0))
            canvas = Image.new("RGB", (max(img.width, 28), max(img.height, 28)), c)
            canvas.paste(img, ((canvas.width - img.width) // 2, (canvas.height - img.height) // 2))
            img = canvas
        return img

    def generate(rows, out_path, append=False):
        """Batched greedy generation over rows; streams each prediction to out_path on the Volume."""
        # GOTCHA: line items are generated 16 at a time (left padding). One at a time took ~20 s per line on
        # an A100 (base output often runs to the 400-token cap, smoke test 2026-12-01). Pages stay batch 1.
        proc.tokenizer.padding_side = "left"
        prompt = proc.apply_chat_template(msgs(), add_generation_prompt=True)
        batches, cur = [], []
        for r in rows:
            if r["max_new"] > 1000:
                batches.append([r])
            else:
                cur.append(r)
                if len(cur) == 16:
                    batches.append(cur); cur = []
        if cur:
            batches.append(cur)
        out, pf = [], open(out_path, "a" if append else "w")
        for b in batches:
            imgs = [load_img(r["jpg"]) for r in b]
            inp = proc(text=[prompt] * len(b), images=imgs, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=max(r["max_new"] for r in b), do_sample=False, repetition_penalty=1.05)
            n_in = inp["input_ids"].shape[1]
            for r, g in zip(b, gen):
                new = g[n_in:]
                n_tok = int((new != proc.tokenizer.pad_token_id).sum())
                out.append({"id": r["id"], "pred": proc.decode(new, skip_special_tokens=True), "native_xml": True,
                            "gpu": gpu_now, "finish": "length" if n_tok >= r["max_new"] else "stop"})
                pf.write(json.dumps(out[-1], ensure_ascii=False) + "\n")
            pf.flush(); vol.commit()
        pf.close()
        return out

    def dev_cer(preds):
        """Micro trimmed letter CER of dev predictions, with the same scorer as eval/cli.py."""
        sys.path.insert(0, "/root")
        from eval.metrics import score_prediction
        ref = {r["id"]: r["ref"] for r in dev_rows}
        d = n = 0
        for p in preds:
            m = score_prediction(p["pred"], ref[p["id"]], is_native_xml=True)
            d += m["trim_letter_d"]; n += m["trim_letter_n"]
        return d / max(n, 1)

    import os
    os.makedirs(f"/runs/{tag}/{name}", exist_ok=True)
    done = set()
    if resume:
        info = {**json.load(open(f"/runs/{tag}/{name}/info.json")), "resume_gpu": info["gpu"]}
        done = {json.loads(l)["id"] for l in open(f"/runs/{tag}/{name}/preds.jsonl") if l.strip()}
        info["resumed_after"] = len(done)
        if name != "base":
            from peft import PeftModel
            sub = f"adapter_ep{info['chosen_epoch']}" if "chosen_epoch" in info else "adapter"
            model = PeftModel.from_pretrained(model, f"/runs/{tag}/{name}/{sub}").merge_and_unload()
    if name != "base" and not resume:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file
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
        per_epoch = math.ceil(len(train_rows) / accum)
        steps = per_epoch * epochs
        sched = get_cosine_schedule_with_warmup(opt, max(1, steps // 20), steps)
        t1, losses, dev = time.time(), [], []
        for ep in range(1, epochs + 1):
            order = train_rows[:]
            random.shuffle(order)   # a fresh shuffle each epoch; epoch 1 matches run1's single-pass order
            model.train()
            run = 0.0
            for i, r in enumerate(order):
                loss = model(**encode(r)).loss / accum
                loss.backward()
                run += loss.item() * accum
                if (i + 1) % accum == 0 or i == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad()
                if (i + 1) % 100 == 0:
                    losses.append(round(run / 100, 4)); print(f"{name} ep{ep}: {i + 1}/{len(order)} loss {run / 100:.4f}", flush=True); run = 0.0
            sub = "adapter" if epochs == 1 else f"adapter_ep{ep}"
            model.save_pretrained(f"/runs/{tag}/{name}/{sub}")
            vol.commit()
            if dev_rows:
                model.eval()
                model.gradient_checkpointing_disable()
                cer = dev_cer(generate(dev_rows, f"/runs/{tag}/{name}/dev_ep{ep}.preds.jsonl"))
                model.gradient_checkpointing_enable()
                dev.append({"epoch": ep, "dev_trim_letter_cer": round(cer, 5)})
                print(f"{name} ep{ep}: dev CER {cer:.4f}", flush=True)
                open(f"/runs/{tag}/{name}/info.json", "w").write(json.dumps({**info, "dev": dev})); vol.commit()
        info.update({"train_examples": len(train_rows), "epochs": epochs, "updates": steps,
                     "train_s": round(time.time() - t1, 1), "loss_every_100": losses})
        if dev:
            # GOTCHA: ties go to the EARLIER epoch (min over a list in epoch order), fixed before any result.
            best = min(dev, key=lambda x: x["dev_trim_letter_cer"])["epoch"]
            info.update({"dev": dev, "chosen_epoch": best})
            if best != epochs:
                set_peft_model_state_dict(model, load_file(f"/runs/{tag}/{name}/adapter_ep{best}/adapter_model.safetensors"))
        model = model.merge_and_unload()
        model.gradient_checkpointing_disable()
    model.eval()
    open(f"/runs/{tag}/{name}/info.json", "w").write(json.dumps(info))
    t2 = time.time()
    preds = generate([r for r in eval_rows if r["id"] not in done], f"/runs/{tag}/{name}/preds.jsonl", append=bool(done))
    info["eval_s" if not resume else "resume_eval_s"] = round(time.time() - t2, 1)
    open(f"/runs/{tag}/{name}/info.json", "w").write(json.dumps(info))
    vol.commit()
    return {"info": info, "preds": preds}


def rows_from(jsonl, with_target, max_new=None, with_ref=False):
    """Load example/eval rows from a repo-relative JSONL, attaching image bytes (and the ref for dev rows)."""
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
        if with_ref:
            row["ref"] = r["ref"]
        out.append(row)
    return out


EVALS = {  # name -> (refs jsonl, max new tokens); pages use 5000, lines 400 (run1)
    "tq_lines": ("data/raw/tq2025_test/refs.jsonl", 400),
    "tq_pages": ("data/raw/tq2025_test/pages_one_per_book.jsonl", 5000),
    "catmus_test": ("data/raw/catmus_eval/test/refs.jsonl", 400),
}


def fetch(tag, arms, od):
    """Copy each arm's info.json, test preds and per-epoch dev preds from the Volume into od."""
    for k in arms:
        try:
            names = [e.path.rsplit("/", 1)[-1] for e in vol.listdir(f"{tag}/{k}")]
        except Exception as ex:
            print(f"arm {k}: nothing on volume ({type(ex).__name__})", flush=True)
            continue
        for fn in names:
            if fn == "info.json" or fn.endswith(".jsonl"):
                (od / f"{k}.{fn}").write_bytes(b"".join(vol.read_file(f"{tag}/{k}/{fn}")))
        print(f"arm {k}: fetched {sorted(n for n in names if n == 'info.json' or n.endswith('.jsonl'))}", flush=True)


def main():
    """CLI: run --arms in parallel A100 containers, or --fetch a finished tag; results under train/runs/<tag>/.

    Arms: base (no training), real (real lines), synth (real lines + synthetic pages, run1's name),
    synthonly (synthetic pages only). --eval picks the test sets (run1: tq_lines,tq_pages).
    --epochs N with --dev scores every epoch on the CATMuS dev lines and tests the best one.
    --detach keeps the Modal app running if this laptop disconnects; then use --fetch later.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base,real,synth")
    ap.add_argument("--key", default="FRESH1")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--eval", default="tq_lines,tq_pages")
    ap.add_argument("--synth-set", default="train/sets/synth_pages.jsonl")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--dev", action="store_true", help="score each epoch on data/raw/catmus_eval/dev; test the best")
    ap.add_argument("--detach", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="only download a tag's results from the Volume")
    ap.add_argument("--resume", action="store_true", help="finish an arm's test from its saved adapter; no training")
    ap.add_argument("--smoke", action="store_true", help="8 train rows + 4 eval rows: catch setup errors cheaply")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "train"))
    import modal_keys
    ws = modal_keys.use_key(a.key)
    arms = a.arms.split(",")
    od = ROOT / "train" / "runs" / a.tag
    od.mkdir(parents=True, exist_ok=True)
    if a.fetch:
        fetch(a.tag, arms, od)
        return
    real = rows_from("train/sets/real_lines.jsonl", True)
    synth = rows_from(a.synth_set, True)
    ev = [r for name in a.eval.split(",") for r in rows_from(EVALS[name][0], False, EVALS[name][1])]
    dev = rows_from("data/raw/catmus_eval/dev/refs.jsonl", False, 400, with_ref=True) if a.dev else None
    sets = {"base": [], "real": real, "synth": real + synth, "synthonly": synth}
    if a.smoke:
        sets = {k: (v[:6] + synth[:2] if k == "synth" else v[:8]) for k, v in sets.items()}
        ev = ev[:3] + ev[-1:]
        dev = dev[:4] if dev else None
    print(f"workspace {ws} ({a.key}); GPU {GPU}; arms {arms}; train sizes "
          f"{ {k: len(sets[k]) for k in arms} }; eval {len(ev)}; dev {len(dev) if dev else 0}; epochs {a.epochs}", flush=True)
    t = time.time()
    with app.run(detach=a.detach):
        calls = {k: arm.spawn(k, [] if a.resume else sets[k], ev, 0, a.tag, a.epochs if k != "base" else 1,
                              None if (a.resume or k == "base") else dev, a.resume)
                 for k in arms}
        for k, c in calls.items():
            try:
                print(json.dumps(c.get()["info"]), flush=True)
            except Exception as ex:  # timeout or crash: whatever reached the Volume is still recovered below
                print(f"arm {k} FAILED: {type(ex).__name__}: {ex}", flush=True)
            fetch(a.tag, [k], od)
            print(f"arm {k} saved; local wall {round(time.time() - t, 1)} s", flush=True)


if __name__ == "__main__":
    main()
