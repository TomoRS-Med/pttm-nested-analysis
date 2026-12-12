"""NumPy port of the presentation's ridge-logistic nested validation engine."""
from itertools import combinations
import numpy as np

P = 14
N = 13
MASKS = np.arange(1 << P, dtype=np.int32)
BITS = np.arange(P, dtype=np.int32)
ON = ((MASKS[:, None] >> BITS) & 1).astype(bool)
SIZE = ON.sum(1)
PAIRS = list(combinations(range(N), 2))

def preprocess(x, train):
    q = x[train]
    n = np.isfinite(q).sum(axis=0)
    mean = np.nansum(q, axis=0) / np.maximum(n, 1)
    sd = np.sqrt(np.nansum((q-mean)**2, axis=0) / np.maximum(n, 1))
    live = (n >= 3) & (sd >= 1e-10)
    z = np.zeros_like(x)
    z[:,live] = np.nan_to_num((x[:,live] - mean[live]) / sd[live])
    return z, int(np.sum((1 << BITS) * live))

def ridge_batch(x, y, train, masks):
    """Fit models jointly in batches, then subtract each training-only threshold."""
    use = np.where(np.any(ON[masks], axis=0))[0]
    rows = np.asarray(train)
    train_y = y[rows]
    a = np.ones((len(masks),len(x),len(use)+1))
    a[:,:,1:] = x[None,:,use] * ON[masks][:,None,use]
    q = a[:,rows,:]
    coef = np.zeros((len(masks),len(use)+1))
    coef[:,0] = np.log(train_y.sum() / (len(rows)-train_y.sum()))
    penalty = np.r_[0., np.full(len(use),4.)]
    diag = np.arange(len(penalty))
    for _ in range(35):
        s = np.einsum('bni,bi->bn',q,coef)
        p = 1 / (1+np.exp(-s))
        g = np.einsum('bni,bn->bi',q,p-train_y) + coef*penalty
        active = np.max(np.abs(g),axis=1) >= 1e-9
        if not np.any(active):
            break
        w = p*(1-p)
        h = np.einsum('bni,bn,bnj->bij',q[active],w[active],q[active])
        h[:,diag,diag] += penalty
        coef[active] -= np.linalg.solve(h,g[active,:,None])[:,:,0]
    v = np.einsum('bni,bi->bn',a,coef)
    u = np.sort(v[:,rows],axis=1)
    cuts = np.column_stack((u[:,0]-1e-8,(u[:,:-1]+u[:,1:])/2,u[:,-1]+1e-8))
    ok = np.column_stack((np.ones(len(u),bool), np.diff(u,axis=1)>=1e-10,np.ones(len(u),bool)))
    positive = v[:,rows,None] >= cuts[:,None,:]
    rank = positive[:,train_y==1].mean(axis=1) + (~positive[:,train_y==0]).mean(axis=1)
    rank[~ok] = -1
    eligible = rank >= rank.max(axis=1,keepdims=True)-1e-10
    best = np.argmin(np.where(eligible,abs(cuts),np.inf),axis=1)
    return v-cuts[np.arange(len(v)),best,None]

def classes(score):
    return score >= -1e-10

def fixed_analysis(x,y,mask):
    scores = [[] for _ in x]
    hits = both = 0
    for i,j in PAIRS:
        if y[i]==y[j]: continue
        tr = [k for k in range(N) if k not in (i,j)]
        z,live = preprocess(x,tr)
        v = ridge_batch(z,y,tr,np.array([mask&live]))[0]
        for k in (i,j,N): scores[k].append(v[k])
        a,b = classes(v[[i,j]]) == y[[i,j]]
        hits += int(a)+int(b)
        both += int(a and b)
    return scores,hits,both

def nested(x,y):
    cache={}
    hits=both=0
    folds=[]
    cross = [(i,j) for i,j in PAIRS if y[i]!=y[j]]
    for i,j in cross:
        tr = [k for k in range(N) if k not in (i,j)]
        s=np.zeros(len(MASKS),np.int16)
        t=np.zeros_like(s)
        for a,b in cross:
            if a not in tr or b not in tr: continue
            key=tuple(sorted((i,j,a,b)))
            if key not in cache:
                ti=[k for k in range(N) if k not in key]
                z,live=preprocess(x,ti)
                reduced=MASKS[(MASKS&live)==MASKS]
                flags = np.zeros((len(MASKS),4),bool)
                for m in np.array_split(reduced,max(1,(len(reduced)+511)//512)):
                    flags[m] = classes(ridge_batch(z,y,ti,m)[:,key])
                cache[key]=flags[MASKS&live]
            f=cache[key]
            aa=f[:,key.index(a)]==y[a]
            bb=f[:,key.index(b)]==y[b]
            s+=aa
            s+=bb
            t+=aa&bb
        # Objective is lexicographic: correct individuals, correct pairs, fewer features, lower mask.
        score=((s.astype(np.int64)*31+t)*15-SIZE)*(1<<P)-MASKS
        win=1+int(np.argmax(score[1:]))
        z,live=preprocess(x,tr)
        v=ridge_batch(z,y,tr,np.array([win&live]))[0]
        a,b=classes(v[[i,j]])==y[[i,j]]
        hits+=int(a)+int(b)
        both+=int(a and b)
        folds.append((i,j,win,int(s[win]),int(t[win]),int(a),int(b),float(v[N])))
    return hits,both,folds
