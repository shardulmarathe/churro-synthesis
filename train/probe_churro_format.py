"""GPU probe (approved by Shardul 2026-12-01): what does base churro-3B actually emit for our pages?

The researcher found a conflict. The released inference code asks for HistoricalDocument XML,
while the paper describes plain-text training targets. Our training format (train/format.py) must
match what the model really produces, so this runs base stanford-oval/churro-3B on a few synthetic
pages with its own native prompt and saves the raw outputs for inspection. No training, no scoring
of any locked test.

Runs on Modal with the FRESH1 key (train/modal_keys.py) on one L4 GPU: about 20 minutes, about
$0.30 estimated. Reads page PNGs given on the command line; writes
synth/out/probe/<page>.native.txt and probe.json (timings, token counts, finish reasons).
Decoding follows the OVAL kit and CHURRO repo: greedy, repetition_penalty 1.05,
pixel bounds 256..3072 x 28x28 (OCR-JIT common.py:36-37).

GOTCHA: max_new_tokens is capped at 6144 to bound cost. A dense glossed page (~190 lines) may hit
the cap; finish == "length" is recorded rather than hidden.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent

SYSTEM = "Transcribe the entirety of this historical document to XML format."  # churro_ocr presets.py:33-36
MODEL = "stanford-oval/churro-3B"
GPU = "L4"
MAX_NEW = 6144


# GOTCHA: Modal requires the app and function at module scope (it re-imports this file inside the
# container). Nothing at module scope may need .env or the repo layout: modal_keys is imported in
# main() only, on the local side.
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "transformers==4.51.3", "accelerate==1.6.0", "pillow", "qwen-vl-utils==0.0.10"))
app = modal.App("churro-format-probe")


@app.function(image=image, gpu=GPU, timeout=45 * 60)
def run(pages, max_new=6144):
    """Load churro-3B once, transcribe each (name, image bytes) natively, return raw outputs.

    Used both for synthetic pages (format probe) and for real TranscriboQuest line crops and pages
    (base-model baseline); max_new bounds generation per item.
    """
    import io
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL, min_pixels=256 * 28 * 28, max_pixels=3072 * 28 * 28)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
    out = {"load_s": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(0), "pages": []}
    for name, data in pages:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = proc(text=[prompt], images=[img], return_tensors="pt").to("cuda")
        t = time.time()
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
        new = gen[0, inp["input_ids"].shape[1]:]
        text = proc.decode(new, skip_special_tokens=True)
        out["pages"].append({"page": name, "text": text, "new_tokens": int(new.shape[0]),
                             "finish": "length" if new.shape[0] >= max_new else "stop",
                             "seconds": round(time.time() - t, 1), "image_size": list(img.size)})
    return out


def main():
    """CLI: run the probe on --pages (PNG paths) with --key FRESH1|FRESH2; save outputs locally."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", nargs="*", default=[])
    ap.add_argument("--key", default="FRESH1")
    ap.add_argument("--out", default="synth/out/probe")
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--list", help="JSONL with an 'image' field per row (repo-relative); used instead of --pages")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "train"))
    import modal_keys
    ws = modal_keys.use_key(a.key)

    paths = [Path(p) for p in a.pages]
    if a.list:
        paths += [ROOT / json.loads(l)["image"] for l in open(ROOT / a.list, encoding="utf-8") if l.strip()]
    payload = [(p.stem, p.read_bytes()) for p in paths]
    print(f"using Modal workspace {ws} ({a.key}); GPU {GPU}; {len(payload)} images", flush=True)
    t = time.time()
    with app.run():
        res = run.remote(payload, a.max_new)
    res["wall_s"] = round(time.time() - t, 1)
    od = ROOT / a.out
    od.mkdir(parents=True, exist_ok=True)
    for p in res["pages"]:
        (od / f"{p['page']}.native.txt").write_text(p["text"], encoding="utf-8")
    (od / "probe.json").write_text(json.dumps({k: v for k, v in res.items() if k != "pages"} |
                                              {"pages": [{k: v for k, v in p.items() if k != "text"} for p in res["pages"]]}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "pages"}, indent=1))
    for p in res["pages"]:
        print(p["page"], p["new_tokens"], "tokens", p["finish"], p["seconds"], "s")


if __name__ == "__main__":
    main()
