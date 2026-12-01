"""v6 audit: audit5 (exact GT / exact cut substring, train-only, blocklist, banned paths, no dup on page) PLUS
no line reused across pages, wear inside its range, text ends >= 77% of the leaf, <=1 note hand, gloss from the
main codex, no codex of dev_reserved_v2 / fresh / locked Clm in the set.   python3 audit6.py 'out/v6_overnight/*.png'"""
import json, glob, sys, collections
import audit5
DEV = '/workspace/churro-review/prep/dev/dev_reserved_v2.jsonl'; FRESH = '/workspace/churro-review/prep/fresh/fresh.jsonl'
def codices(p): return {(json.loads(l).get('manuscript') or '').lower() for l in open(p)}
import os as _os, re as _re
# only page files: v6_*.png with a matching v6_*.json (logs, sheets, closeups, previews are ignored)
_arg = sys.argv[1]; _d = _arg if _os.path.isdir(_arg) else _os.path.dirname(_arg)
fs = sorted(f for f in glob.glob(_os.path.join(_d, 'v6_*.png')) if _os.path.exists(f[:-4] + '.json') and (_os.path.isdir(_arg) or glob.fnmatch.fnmatch(f, _arg) or _arg.endswith('*.png') or _arg.endswith('*')))
if not fs: sys.exit('audit6: no v6_*.png + .json pages in ' + _d)
n, cuts, bad = audit5.audit(fs)
seen = collections.defaultdict(list); bad_ms = codices(DEV) | codices(FRESH)
for f in fs:
    J = json.load(open(f[:-4] + '.json'))
    lo, hi = J['wear_range']
    if not (lo <= J['wear'] <= hi): bad.append((f, None, 'wear outside range'))
    if str(J.get('contrast_check', {}).get('wear_layers', '')).startswith('none'): bad.append((f, None, 'no visible wear (wear must be applied in range)'))
    if J['text_bottom_frac'] < 0.77: bad.append((f, None, 'text ends above 77% of leaf'))
    notes = {l['manuscript'] for l in J['lines'] if l['role'] == 'note'}
    if len(notes) > 1: bad.append((f, None, f'{len(notes)} note hands'))
    mains = {l['manuscript'] for l in J['lines'] if l['role'] == 'main'}; gl = {l['manuscript'] for l in J['lines'] if l['role'] == 'gloss'}
    if gl and not gl <= mains and J['lines'][0]['dataset'] != 'paris_bible_project': bad.append((f, None, f'gloss from another codex {gl - mains}'))
    for l in J['lines']:
        seen[(l['dataset'], l['image'], tuple(l.get('char_span') or ()))].append(f)
        if l['manuscript'].lower() in bad_ms: bad.append((f, l['unit'], 'dev/fresh codex'))
# v6b: every placed line must pass the extra-writing check (no interlinear / neighbour-line ink outside its label)
import os; os.environ.setdefault('OUTDIR', '/tmp/audit6_scratch')
import lineqa
from compose import load_hand
_h = {}
for f in fs:
    for l in json.load(open(f[:-4] + '.json'))['lines']:
        k = (l['dataset'], l['manuscript'])
        if k not in _h: _h[k] = {x['r']['image']: x for x in load_hand(*k)}
        src = _h[k].get(l['image'].split(f"/extra_data/{l['dataset']}/")[1])
        if src is None: bad.append((f, l['unit'], 'source line not in loader (cannot QA)'))
        elif not lineqa.no_extra_writing(src): bad.append((f, l['unit'], 'crop holds writing not in its label'))
for k, v in seen.items():
    if len(v) > 1: bad.append((v, k[1], 'line reused across pages'))
print('pages', len(fs), 'lines', n, 'cut pieces', cuts, 'problems', len(bad)); print(bad[:20])
