"""Build exclusion set: Clm 3501, every eval/test/reserved/heldout split we know of."""
import json, glob, os, re, unicodedata
R='/workspace'
SRC = [
 f'{R}/churro-review/prep/fresh/fresh.jsonl', f'{R}/churro-review/prep/eval_job/data/fresh.jsonl',
 f'{R}/churro-review/prep/eval_job/data/heldout_sample.jsonl', f'{R}/churro-review/prep/eval_job/data/guess_eval/eval.jsonl',
 f'{R}/churro-review/prep/dev_job/data/dev_v2.jsonl', f'{R}/churro-review/prep/dev/dev_reserved.jsonl',
 f'{R}/churro-review/prep/dev/dev_reserved_v2.jsonl', f'{R}/churro-review/cc_synth/dev_candidate/dev_candidate.jsonl',
 f'{R}/churro-review/cc_synth/realink/bank_test.jsonl',
 f'{R}/cs224v/OCR-JIT/data/catmus/test.jsonl', f'{R}/cs224v/OCR-JIT/data/latin/test.jsonl',
 f'{R}/cs224v/OCR-JIT/data/latin/baseline_e2e_test.jsonl',
] + glob.glob(f'{R}/cs224v/OCR-JIT/data/latin/*.jsonl') \
  + glob.glob(f'{R}/cs224v/extra_data/*/heldout.jsonl') + glob.glob(f'{R}/cs224v/extra_data/*/excluded.jsonl') \
  + glob.glob(f'{R}/cs224v/extra_data/*/catmus_test_overlap.jsonl')
def norm(t): return re.sub(r'\s+',' ',unicodedata.normalize('NFC',t or '')).strip().lower()
def build():
    ms, imgs, texts, used = set(), set(), set(), []
    for p in SRC:
        if not os.path.exists(p): continue
        used.append(p)
        for l in open(p):
            try: r=json.loads(l)
            except Exception: continue
            for k in ('manuscript','shelfmark','leaf','hand'):
                if r.get(k): ms.add(norm(str(r[k])))
            if r.get('image'): imgs.add(os.path.basename(str(r['image'])))
            t=norm(r.get('target'))
            if len(t)>=12: texts.add(t)
    return ms, imgs, texts, used
def bad_ms(m): 
    m=norm(m)
    if any(k in re.sub(r'[^a-z0-9]', '', m) for k in ('hdschr25', 'ubl758')): return True   # alias MSS found in earlier leak audit (Berlin SBB Hdschr. 25, UBL 758)
    if 'toronto' in m and re.search(r'\b0?1114\b|\b0?1237\b', m): return True   # Toronto Fisher MSS 01114 (CATMuS dev origin), 01237 (Italian): excluded in LAYOUTS.md, now in code
    if re.search(r'\binc\.?\s*\d', m) or 'incunab' in m or 'mazarine, inc' in m: return True   # incunabula = print (Mazarine Inc. 59)
    return ('3501' in m) or ('vatican' in m) or ('vat.' in m) or ('iforal' in m) or ('gwalther' in m)

def pbp_codex(m): return re.sub(r'^\d+\.', '', str(m)).split('_')[0].lower()
_PBP = None
def pbp_bad():
    global _PBP
    if _PBP is None:
        _PBP = set()
        for f in ('heldout', 'excluded'):
            p = f'/workspace/cs224v/extra_data/paris_bible_project/{f}.jsonl'
            if os.path.exists(p):
                for l in open(p): _PBP.add(pbp_codex(json.loads(l)['manuscript']))
    return _PBP
def key(s): return re.sub(r'[^a-z0-9]','',norm(s))
# alias matching (v5): library tag + lat/latin + number, so 'Latin8236' == 'Paris, BnF, lat. 8236' == 'BnFLatin8236'
def aliases(m):
    c = re.sub(r'[^a-z0-9]', ' ', norm(m)).replace('latin', 'lat')
    return {t + n for t, n in re.findall(r'(lat|clm|nal)\s*0*(\d{2,6})(?!\d)', c)}
_A = None
def alias_set():
    global _A
    if _A is None:
        ms, _, _, _ = build(); _A = set()
        for m in ms: _A |= aliases(m)
        _A |= {'lat8236', 'bnf8236', 'clm3501'}   # CREMMA Latin8236 = BnF lat. 8236 (eval MS under another name)
    return _A
_B=None
def blocked(row):
    global _B
    if _B is None:
        ms,imgs,texts,_=build(); _B=(set(key(m) for m in ms if len(key(m))>=5),imgs,texts)
    bk,imgs,texts=_B
    m=key(row.get('manuscript',''))+'|'+key(row.get('leaf',''))
    if bad_ms(row.get('manuscript','')) or bad_ms(row.get('leaf','')): return 'clm3501/banned'
    if row.get('split')!='train': return 'not train'
    if row.get('catmus_test_overlap'): return 'catmus_test_overlap'
    if 'paris_bible_project' in str(row.get('source', '')) + str(row.get('image', '')) or 'parisbible' in str(row.get('source', '')):
        if pbp_codex(row.get('manuscript')) in pbp_bad(): return 'PBP codex also in held-out'
    if row.get('catmus_train_overlap'): return 'same MS as a CATMuS hand (could sit in an eval set under another name)'
    if str(row.get('unit', '')).startswith('dev') or '/dev' in str(row.get('image', '')): return 'CATMuS dev split origin'
    if 'print' in str(row.get('script_medium','')).lower(): return 'print'
    mk=key(row.get('manuscript',''))
    for b in bk:
        if mk and (mk==b or (len(mk)>=6 and mk in b) or (len(b)>=8 and b in mk)): return 'ms in eval:'+b
    al = aliases(row.get('manuscript', '')) | aliases(row.get('shelfmark', '')) | aliases(row.get('leaf', ''))
    hit = al & alias_set()
    if hit: return 'alias of eval MS:' + ','.join(sorted(hit))
    if os.path.basename(row.get('image',''))in imgs: return 'image in eval'
    if norm(row.get('target')) in texts: return 'text in eval'
    return None
