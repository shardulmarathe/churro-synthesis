"""Draw the book-level train / dev / test split from registry/books.csv and check it for leaks.

Every codex gets exactly one role. Test and dev books are drawn only from books the registry marks
eligible_test, and they are stratified by century so the test is not all one period. Everything
else that is eligible_train becomes train, which is also the only pool the ink bank may read. A
near-duplicate text check then compares every sampled dev/test line against all train lines,
because the old fresh test was ruined by near-copies filed under a different shelfmark.

Reads registry/books.csv and data/raw/catmus_medieval/*/*.parquet (text columns only). Writes
split/split.json (roles, sampled eval line ids, leak report) and prints a summary. It does not
freeze anything: freezing is a separate, deliberate step taken after Shardul approves the draft.

GOTCHA: selection is a pure function of (SEED, registry contents). Re-running after seeing scores
and changing SEED is the "redraw a fresh test after seeing scores" move the rules forbid. Change
SEED only before any model has been scored on the split, and record why.
"""

import collections
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "registry" / "books.csv"
RAW = ROOT / "data" / "raw" / "catmus_medieval"
OUT = ROOT / "split" / "split.json"

SEED = "20261201"
N_TEST, N_DEV = 16, 10        # the Nov 30 test had 8 manuscripts, too few for a by-book bootstrap
MIN_LINES, MAX_LINES = 50, 1500  # tiny books are too noisy to score; the largest stay in train as ink sources
EVAL_LINES_PER_BOOK = 100     # cap so one big book cannot dominate the micro CER
NEAR_DUP_CER = 0.25           # same cutoff that caught the Clm 6375 near-copies (leak_clm6375.json)
SHINGLE = 12                  # letters-only n-gram length used to find near-duplicate candidates
# Train books that must stay in train even when a dev/test book shares their text: the eval book
# is rejected and replaced by the next book in rank() order instead. Decided by Shardul on
# 2026-12-01, option (a): Saint-Omer 716 is the best two-column ink source; Le Havre Bm 332 (dev)
# holds the same saint's life, so Le Havre is the one that goes.
PROTECT_TRAIN = {"Saint-Omer, BM 716, Tome 7"}


def rank(key):
    """Deterministic pseudo-random rank of a string under SEED (sha256), used for every draw."""
    return hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()


def stratum(century):
    """Century band used for stratifying dev/test: early (9-11), 12, 13, 14, 15."""
    c = int(century)
    return "09-11" if c <= 11 else str(c)


def pick_eval_books(books, rejected=frozenset()):
    """Choose test then dev books, proportional to each century band's share of candidates.

    Only eligible_test books between MIN_LINES and MAX_LINES are candidates, minus `rejected`
    (eval books that collided with a PROTECT_TRAIN book). Within a band, books are taken in rank()
    order, so the draw is reproducible and no one hand-picks a book.
    """
    cand = [b for b in books if b["eligible_test"] == "1" and MIN_LINES <= int(b["lines"]) <= MAX_LINES
            and b["shelfmark"] not in rejected]
    bands = collections.defaultdict(list)
    for b in cand:
        bands[stratum(b["century_max"])].append(b)
    for v in bands.values():
        v.sort(key=lambda b: rank(b["shelfmark"]))

    def take(n, used):
        """Allocate n books across bands by largest remainder, skipping books already used."""
        avail = {k: [b for b in v if b["shelfmark"] not in used] for k, v in bands.items()}
        total = sum(len(v) for v in avail.values())
        quota = {k: n * len(v) / total for k, v in avail.items()}
        alloc = {k: int(q) for k, q in quota.items()}
        for k in sorted(quota, key=lambda k: quota[k] - alloc[k], reverse=True)[: n - sum(alloc.values())]:
            alloc[k] += 1
        return [b for k, v in avail.items() for b in v[: alloc[k]]]

    test = take(N_TEST, set())
    dev = take(N_DEV, {b["shelfmark"] for b in test})
    return test, dev, len(cand)


def load_lines():
    """Return {shelfmark: [(line_id, text), ...]} for Latin rows; line_id = 'split/file#row'."""
    out = collections.defaultdict(list)
    for f in sorted(glob.glob(str(RAW / "*" / "*.parquet"))):
        rel = str(Path(f).relative_to(RAW))
        t = pq.read_table(f, columns=["text", "shelfmark", "language"]).to_pylist()
        for i, r in enumerate(t):
            if r["language"] == "Latin":
                out[r["shelfmark"]].append((f"{rel}#{i}", r["text"] or ""))
    return out


def skeleton(s):
    """Letters-only, u/v and i/j folded: the representation the near-duplicate check compares."""
    s = "".join(ch for ch in (s or "").lower() if "a" <= ch <= "z")
    return s.replace("v", "u").replace("j", "i")


def lev(a, b):
    """Plain Levenshtein distance (lines are short, so the O(len*len) loop is fast enough)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def near_duplicates(eval_lines, train_lines):
    """Find eval lines whose skeleton is within NEAR_DUP_CER of some train line.

    Candidates come from shared SHINGLE-grams, then the exact skeleton CER confirms. Lines shorter
    than 2*SHINGLE letters are too short to judge and are counted separately, not silently passed.
    """
    index = collections.defaultdict(set)
    tr = []
    for lid, book, text in train_lines:
        sk = skeleton(text)
        tr.append((lid, book, sk))
        for k in range(0, max(0, len(sk) - SHINGLE + 1), 3):
            index[sk[k:k + SHINGLE]].add(len(tr) - 1)
    exact = {}
    for j, (_, _, sk) in enumerate(tr):
        exact.setdefault(sk, j)
    hits, too_short = [], 0
    for lid, book, text in eval_lines:
        sk = skeleton(text)
        if len(sk) < 2 * SHINGLE:
            # too short for shingles: only an identical skeleton counts, and lines under 8 letters
            # ("et", a numeral) are too generic to call a leak at all
            if len(sk) >= 8 and sk in exact:
                j = exact[sk]
                hits.append({"eval_line": lid, "eval_book": book, "train_line": tr[j][0],
                             "train_book": tr[j][1], "skel_cer": 0.0, "short_exact": True})
            elif len(sk) < 8:
                too_short += 1
            continue
        cands = collections.Counter()
        for k in range(len(sk) - SHINGLE + 1):
            for j in index.get(sk[k:k + SHINGLE], ()):
                cands[j] += 1
        for j, _ in cands.most_common(5):
            d = lev(sk, tr[j][2]) / max(1, len(sk))
            if d <= NEAR_DUP_CER:
                hits.append({"eval_line": lid, "eval_book": book, "train_line": tr[j][0],
                             "train_book": tr[j][1], "skel_cer": round(d, 3)})
                break
    return hits, too_short


def main():
    """Draw the split, sample eval lines, run the leak check, write split.json, print a summary."""
    books = list(csv.DictReader(open(REGISTRY, encoding="utf-8")))
    lines = load_lines()
    text_of = {lid: t for s in lines for lid, t in lines[s]}
    rejected = {}
    while True:
        test, dev, n_cand = pick_eval_books(books, frozenset(rejected))
        role = {b["shelfmark"]: "test" for b in test} | {b["shelfmark"]: "dev" for b in dev}
        for b in books:
            if b["shelfmark"] not in role:
                role[b["shelfmark"]] = "train" if b["eligible_train"] == "1" else "excluded"
        eval_sample = {}
        for s in role:
            if role[s] in ("test", "dev"):
                ls = sorted(lines[s], key=lambda x: rank(x[0]))[:EVAL_LINES_PER_BOOK]
                eval_sample[s] = sorted(l[0] for l in ls)
        eval_lines = [(lid, s, text_of[lid]) for s in eval_sample for lid in eval_sample[s]]
        prot = [(lid, s, t) for s in PROTECT_TRAIN if role.get(s) == "train" for lid, t in lines[s]]
        clash, _ = near_duplicates(eval_lines, prot)
        if not clash:
            break
        for h in clash:
            rejected.setdefault(h["eval_book"], h["train_book"])
    # GOTCHA: a train book that shares TEXT with a dev/test book (another copy of the same work, in
    # a different hand) is removed from train, not tolerated. CHURRO could otherwise memorise the
    # wording and look better on the test than its reading justifies. Loop until clean, because
    # removing one book cannot create new hits but the report must show zero at the end.
    removed = {}
    while True:
        train_lines = [(lid, s, t) for s in role if role[s] == "train" for lid, t in lines[s]]
        hits, too_short = near_duplicates(eval_lines, train_lines)
        if not hits:
            break
        for h in hits:
            removed.setdefault(h["train_book"], []).append(h)
            role[h["train_book"]] = "excluded_textdup"
    dev_vs_test, _ = near_duplicates(
        [l for l in eval_lines if role[l[1]] == "test"],
        [l for l in eval_lines if role[l[1]] == "dev"])

    by_role = collections.Counter(role.values())
    info = {b["shelfmark"]: b for b in books}
    summary = {
        "seed": SEED, "n_candidates": n_cand,
        "books": dict(by_role),
        "lines": {r: sum(int(info[s]["lines"]) for s in role if role[s] == r) for r in by_role},
        "eval_lines_sampled": {r: sum(len(eval_sample[s]) for s in eval_sample if role[s] == r) for r in ("test", "dev")},
        "near_dup_eval_vs_train_after_removal": len(hits), "near_dup_test_vs_dev": len(dev_vs_test),
        "train_books_removed_for_shared_text": {b: len(v) for b, v in removed.items()},
        "eval_books_rejected_to_protect_train": rejected,
        "eval_lines_too_short_to_check": too_short,
    }
    OUT.write_text(json.dumps({"summary": summary, "role": role, "eval_lines": eval_sample,
                               "removed_train_books_evidence": removed,
                               "near_duplicates_test_vs_dev": dev_vs_test},
                              indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    for r in ("test", "dev"):
        print(f"\n{r.upper()}")
        for s in sorted((s for s in role if role[s] == r), key=lambda s: int(info[s]["century_max"])):
            b = info[s]
            print(f"  c{b['century_max']:>2}  {b['scripts'].split(':')[0]:<26} {int(b['lines']):>5} lines  {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
