"""Load the allowed Modal credentials from .env into this process, without ever printing them.

Every Modal job in this repo goes through here. It is the one place that enforces Shardul's rule:
only MODAL_FRESH1_* (workspace shardulm) or MODAL_FRESH2_* (workspace shardulmarathe9), never the
old MODAL_TOKEN*, _2, _3 or MODAL2 variables. use_key() sets MODAL_TOKEN_ID/SECRET for the Modal
client from the chosen FRESH pair, after first deleting any MODAL_* variables already in the
environment, so a stale key can never be picked up by accident.

GOTCHA: a token cannot cap spending. The $25-per-key limit has to be set in each workspace's
Modal billing settings; jobs here also log their own estimated and actual cost (train/COSTS.md).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"FRESH1": "shardulm", "FRESH2": "shardulmarathe9"}


def _read_env():
    """Parse .env (KEY=VALUE lines, '#' comments) into a dict. Values are never logged."""
    out = {}
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def use_key(which):
    """Point the Modal client at FRESH1 or FRESH2; return the workspace name (safe to print)."""
    if which not in ALLOWED:
        raise SystemExit(f"key {which!r} not allowed; use one of {sorted(ALLOWED)}")
    env = _read_env()
    tid, sec = env.get(f"MODAL_{which}_TOKEN_ID", ""), env.get(f"MODAL_{which}_TOKEN_SECRET", "")
    if not tid or not sec:
        raise SystemExit(f"MODAL_{which}_TOKEN_ID / _SECRET are empty in .env; fill them first")
    for k in [k for k in os.environ if k.upper().startswith("MODAL")]:
        del os.environ[k]  # drop any old/stray Modal variables before setting the allowed pair
    os.environ["MODAL_TOKEN_ID"], os.environ["MODAL_TOKEN_SECRET"] = tid, sec
    return ALLOWED[which]


def status():
    """Report which FRESH slots are filled (True/False only, never values)."""
    env = _read_env()
    return {w: bool(env.get(f"MODAL_{w}_TOKEN_ID")) and bool(env.get(f"MODAL_{w}_TOKEN_SECRET")) for w in ALLOWED}


if __name__ == "__main__":
    print(status())
