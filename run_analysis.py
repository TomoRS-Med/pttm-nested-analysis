import argparse, csv, math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from functools import partial
import numpy as np
from nested_engine import nested, fixed_analysis, classes
from pathlib import Path

# Column order is part of the original bit-mask tie break.
FEATURES = ('rr_min','hr_bpm','rhc_mpap_mmHg','ldh_U_L','platelets_10e9_L',
            'sbp_mmHg','room_air_spo2_pct','room_air_pao2_mmHg','pvr_WU','trpg_mmHg',
            'hb_g_dl','bnp_pg_ml','ntprobnp_pg_ml','d_dimer_ug_ml')
LOG = {3, 4, 11, 12, 13}
FIXED = (0, 1, 2, 4, 7, 13)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def features(row):
    result = []
    for i,key in enumerate(FEATURES):
        token = str(row.get(key) or '').strip()
        if not token or token.lower() in {'na','nan'}:
            result.append(math.nan)
            continue
        x = float(token)
        if not math.isfinite(x) or (i in LOG and x <= 0):
            raise ValueError('Non-finite or non-positive logged measurement: '+key)
        result.append(math.log(x) if i in LOG else x)
    return result

def load(cohort, index=None):
    rows = read_csv(cohort)
    y = [int(r['death']) for r in rows]
    if len(y)!=13 or set(y)!={0,1} or sum(y)!=6:
        raise ValueError('Expected curated 13-row cohort with six death and seven survival labels')
    extra = read_csv(index) if index else []
    if index and len(extra)!=1:
        raise ValueError('Optional index CSV must have exactly one row')
    return rows, y, [features(r) for r in rows], features(extra[0]) if extra else [math.nan]*14

def perm_worker(x, bits):
    y=np.array([(bits>>j)&1 for j in range(13)])
    return nested(x,y)[0]

def main():
    p=argparse.ArgumentParser(description='PTTM nested internal validation')
    p.add_argument('cohort',type=Path)
    p.add_argument('--index',type=Path,help='One optional private row, never used for training or scoring accuracy')
    p.add_argument('--mode',choices=['nested','fixed','nested-permutation'],default='nested')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.workers < 1: p.error('--workers must be positive')
    _,y,x,extra=load(a.cohort,a.index if a.mode!='nested-permutation' else None)
    x=np.asarray([*x,extra],dtype=float)
    y=np.asarray(y)
    if a.mode=='fixed':
        s,h,b=fixed_analysis(x,y,sum(1<<j for j in FIXED))
        print(f'Fixed exploratory figure: {h}/84 classifications; both correct {b}/42.')
        if a.index: print(f'Index case survival-side: {sum(not classes(z) for z in s[-1])}/42.')
    elif a.mode=='nested':
        h,b,folds=nested(x,y)
        print(f'Nested internal test: {h}/84 classifications; both correct {b}/42.')
        if a.index: print(f'Index case survival-side: {sum(not classes(f[-1]) for f in folds)}/42.')
    else:
        actual=sum(1<<i for i,label in enumerate(y) if label)
        obs=perm_worker(x,actual)
        other=[sum(1<<i for i in c) for c in combinations(range(13),6)]
        other.remove(actual)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            exceed=1+sum(v>=obs for v in pool.map(partial(perm_worker,x),other,chunksize=4))
        print(f'Exact nested permutation: {exceed}/1716, p={exceed/1716:.7f}.')

if __name__=='__main__':
    main()
