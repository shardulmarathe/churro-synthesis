"""Download the Latin part of CATMuS/medieval, pinned to one Hugging Face revision.

This is the first step of the restart: it supplies the real scribal lines (image + human
diplomatic transcription) that the book registry, the split and the ink bank are built from.
It talks only to the public Hugging Face API, uses the standard library only, and writes
data/raw/catmus_medieval/<split>/<file>.parquet plus a MANIFEST.json with each file's sha256.

GOTCHA: "Latin" is chosen from the CATMuS filename prefix `L-Lat`, which is the dataset's own
language tag for the whole file. Rows inside a file are not re-checked here; the registry step does that.
"""

import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "CATMuS/medieval"
# Pinned revision (lastModified 2025-03-11). Changing it changes the data; record why if you do.
REVISION = "e11965909ba89dea89476f665fc4d8541b0bf7a1"
SPLITS = ("train", "dev", "test")
OUT = Path(__file__).resolve().parent / "raw" / "catmus_medieval"


def list_latin_files(split):
    """Return the tree entries (path, size, lfs sha256) of every L-Lat parquet file in one split.

    Calls the Hub tree API at the pinned revision, so the file list cannot drift between runs.
    """
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/{split}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        entries = json.load(r)
    return [
        e for e in entries
        if e["type"] == "file" and e["path"].split("/")[-1].startswith("L-Lat")
    ]


def sha256_of(path):
    """Stream a file through sha256 so multi-hundred-MB parquet files never sit in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(entry):
    """Fetch one file unless an identical copy (same sha256) is already on disk; return its record.

    The expected sha256 is the LFS oid from the tree API. A mismatch raises, rather than being
    skipped, so a corrupt or partial file can never reach the registry.
    """
    dest = OUT / entry["path"]
    want = entry["lfs"]["oid"]
    if dest.exists() and sha256_of(dest) == want:
        return {"path": entry["path"], "size": entry["size"], "sha256": want, "status": "cached"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = (f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
           + urllib.parse.quote(entry["path"]))
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = sha256_of(tmp)
    if got != want:
        raise RuntimeError(f"sha256 mismatch for {entry['path']}: got {got}, want {want}")
    tmp.rename(dest)
    return {"path": entry["path"], "size": entry["size"], "sha256": want, "status": "downloaded"}


def main():
    """Download every Latin file in every split, then write MANIFEST.json describing what landed."""
    records = []
    for split in SPLITS:
        files = list_latin_files(split)
        print(f"{split}: {len(files)} Latin files, {sum(f['size'] for f in files)/1e9:.2f} GB", flush=True)
        for i, e in enumerate(files, 1):
            rec = download(e)
            records.append(rec)
            print(f"  [{i}/{len(files)}] {rec['status']} {e['path']}", flush=True)
    manifest = {"repo": REPO, "revision": REVISION, "license": "CC-BY-4.0",
                "filter": "filename startswith L-Lat", "files": records}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(f"done: {len(records)} files, {sum(r['size'] for r in records)/1e9:.2f} GB -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
