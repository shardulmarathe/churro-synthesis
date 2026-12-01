import json, glob, sys, collections
import blocklist as B
ROWS = {}
def audit(files):
    bad = []; n = 0; cuts = 0
    for f in files:
        J = json.load(open(f[:-4] + '.json')); keys = set()
        for l in J['lines']:
            n += 1; ds = l['dataset']; rel = l['image'].split(f'/extra_data/{ds}/')[1]
            r = ROWS.setdefault(ds, {x['image']: x for x in map(json.loads, open(f'/workspace/cs224v/extra_data/{ds}/train.jsonl'))}).get(rel)
            why = 'row not in train.jsonl' if r is None else B.blocked(r)
            if r is not None and not why:
                if l.get('char_span'):
                    cuts += 1; cs, ce = l['char_span']
                    if l['gt'] != r['target'][cs:ce] or l.get('parent_unit') != r['unit']: why = 'cut label != exact GT substring'
                elif l['gt'] != r['target']: why = 'label != source GT'
            if any(k in l['image'] for k in ('3501', 'OCR-JIT/data/latin', 'Latin8236', 'cremma_medii_aevi')): why = why or 'banned path'
            k = (ds, l['image'], tuple(l.get('char_span') or ()))
            if k in keys: why = why or 'duplicate on page'
            keys.add(k)
            if why: bad.append((f, l['unit'], why))
    return n, cuts, bad
if __name__ == '__main__':
    fs = sorted(glob.glob(sys.argv[1]))
    n, cuts, bad = audit(fs); print('pages', len(fs), 'lines', n, 'cut pieces', cuts, 'problems', len(bad)); print(bad[:20])
