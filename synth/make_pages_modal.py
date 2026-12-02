"""Run synth/make_pages.py on many Modal CPU containers at once, then pull the pages back locally.

This is the same generator, the same seeds and the same QA gate as a laptop run. It only changes
where the work runs: one container per seed, each producing --n pages, about 110 s per page.
- `--upload` copies the CATMuS parquet files that hold the hand pool's books (synth/hands.py:
  main and note hands, the only pools make_pages.py draws from) into the Volume "churro-synthesis-catmus", keeping their
  relative paths, so page.load_codex builds the SAME line_ids ("train/<file>#<row>") as locally.
- `--seeds A-B --n K` spawns one container per seed. Pages land in the Volume "churro-synthesis-pages"
  under <tag>/s<seed>/ as they finish, then are downloaded to synth/out/<tag>_parts/s<seed>/.
The code, split, registry, hand caches and IIIF texture scans are baked into the image from this checkout.

Uses train/modal_keys.py (FRESH1/FRESH2 only). Costs are logged in train/COSTS.md.

GOTCHA: only parquet files holding a hand-pool book are uploaded. If synth/hands.py's pool changes
(new hand_stats), rerun --upload, or load_codex on Modal silently finds 0 lines for the new hand.
GOTCHA: container library versions are pinned to this laptop's .venv (numpy 2.5.5, OpenCV 5.1.0.95,
scipy 1.18.1, pyarrow 26.0.1), so pixels should match a laptop run of the same seed. Labels never
depend on pixels (make_pages.py docstring).
"""

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REPO = "/repo"
CATMUS = f"{REPO}/data/raw/catmus_medieval"

image = (modal.Image.debian_slim(python_version="3.13")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "scipy==1.18.1", "pyarrow==26.0.1")
         .add_local_dir(ROOT / "synth", f"{REPO}/synth", ignore=["out/**", "**/__pycache__/**"])
         .add_local_file(ROOT / "synth" / "out" / "hand_stats.json", f"{REPO}/synth/out/hand_stats.json")
         .add_local_file(ROOT / "synth" / "out" / "gloss_stats.json", f"{REPO}/synth/out/gloss_stats.json")
         .add_local_dir(ROOT / "split", f"{REPO}/split")
         .add_local_dir(ROOT / "registry", f"{REPO}/registry")
         .add_local_dir(ROOT / "data" / "raw" / "iiif", f"{REPO}/data/raw/iiif"))
app = modal.App("churro-synthesis-pages")
catmus = modal.Volume.from_name("churro-synthesis-catmus", create_if_missing=True)
pages = modal.Volume.from_name("churro-synthesis-pages", create_if_missing=True)


@app.function(image=image, cpu=1.0, memory=6144, timeout=2 * 60 * 60,
              volumes={CATMUS: catmus, "/pages": pages})
def gen(seed, n, tag):
    """Run make_pages.py for one seed inside the container; write pages to the pages Volume.

    Output goes to local disk first, then is copied to /pages/<tag>/s<seed>/ and committed, so a
    crash after the run still leaves the finished files on the Volume.
    """
    import shutil
    import subprocess
    t = time.time()
    out = Path(f"/tmp/s{seed}")
    p = subprocess.run([sys.executable, "-I", f"{REPO}/synth/make_pages.py", "--n", str(n), "--seed", str(seed),
                        "--out", str(out)], capture_output=True, text=True)
    dst = Path(f"/pages/{tag}/s{seed}")
    dst.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*") if out.exists() else []:
        shutil.copy(f, dst / f.name)
    (dst / "run.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr + f"\nexit {p.returncode}\n")
    pages.commit()
    return {"seed": seed, "exit": p.returncode, "files": len(list(dst.glob("*.png"))), "seconds": round(time.time() - t, 1)}


def pool_files():
    """Parquet files (relative to data/raw/catmus_medieval) that hold any hand-pool book."""
    sys.path.insert(0, str(ROOT / "synth"))
    import hands as HS
    import pyarrow.parquet as pq
    st = HS.stats()
    want = set(HS.eligible_hands(st)) | set(HS.note_hands(st))   # make_pages draws only these two pools
    raw = ROOT / "data" / "raw" / "catmus_medieval"
    return [str(Path(f).relative_to(raw)) for f in sorted(glob.glob(str(raw / "*" / "*.parquet")))
            if set(pq.read_table(f, columns=["shelfmark"]).column("shelfmark").to_pylist()) & want]


def main():
    """CLI: --upload the pool's parquet files, or generate --seeds A-B (--n pages each) under --tag."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="FRESH1")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--seeds")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tag", default="batch3")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "train"))
    import modal_keys
    print(f"workspace {modal_keys.use_key(a.key)} ({a.key})", flush=True)
    if a.upload:
        files = pool_files()
        raw = ROOT / "data" / "raw" / "catmus_medieval"
        print(f"uploading {len(files)} parquet files", flush=True)
        with catmus.batch_upload(force=True) as b:
            for rel in files:
                b.put_file(str(raw / rel), f"/{rel}")
        print("upload done", flush=True)
        return
    lo, hi = (int(x) for x in a.seeds.split("-"))
    od = ROOT / "synth" / "out" / f"{a.tag}_parts"
    t = time.time()
    with app.run():
        results = list(gen.starmap([(s, a.n, a.tag) for s in range(lo, hi + 1)], return_exceptions=True))
    for r in results:
        print(json.dumps(r if isinstance(r, dict) else {"error": repr(r)}), flush=True)
    print(f"generation wall {round(time.time() - t, 1)} s; downloading", flush=True)
    for s in range(lo, hi + 1):
        d = od / f"s{s}"
        d.mkdir(parents=True, exist_ok=True)
        for e in pages.listdir(f"{a.tag}/s{s}"):
            name = Path(e.path).name
            with open(d / name, "wb") as fh:
                pages.read_file_into_fileobj(e.path, fh)
    print(f"downloaded to {od.relative_to(ROOT)}; total wall {round(time.time() - t, 1)} s", flush=True)


if __name__ == "__main__":
    main()
