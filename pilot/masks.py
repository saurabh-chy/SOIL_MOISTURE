import pandas as pd, numpy as np, itertools, time
from sklearn.ensemble import HistGradientBoostingRegressor
L = pd.read_pickle("long.pkl"); xy = pd.read_pickle("xy.pkl")
DEPTHS=[30,60,90,120,150]
locs = sorted(L.Location.unique()); dates = pd.date_range(L.Date.min(), L.Date.max())
li = {l:i for i,l in enumerate(locs)}; di = {d:i for i,d in enumerate(DEPTHS)}
V = np.full((len(locs),5,len(dates)), np.nan)
ix = (L.Location.map(li).values, L.Depth.map(di).values, ((L.Date - dates[0]).dt.days).values)
V[ix] = L.VW.values
INST = np.zeros_like(V, dtype=bool); INST[ix] = True     # after-install cells
OBS = ~np.isnan(V)
XY = xy.set_index("Location").loc[locs][["x","y"]].values
D = np.sqrt(((XY[:,None,:]-XY[None,:,:])**2).sum(-1)); W = np.where(D>0, 1/np.maximum(D,1)**2, 0)
doy = np.minimum(dates.dayofyear.values, 365); year = dates.year.values

def climatology(train_days):
    """loc x depth x 365 DOY mean from training days, circular 31-day smoothing; network fallback"""
    C = np.full((len(locs),5,365), np.nan)
    S = np.zeros((len(locs),5,365)); N = np.zeros((len(locs),5,365))
    for t in train_days:
        o = OBS[:,:,t]; S[:,:,doy[t]-1] += np.where(o, V[:,:,t], 0); N[:,:,doy[t]-1] += o
    k = np.ones(31)
    def smooth(a):
        ap = np.concatenate([a[...,-15:], a, a[...,:15]], -1)
        return np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), -1, ap)
    Ss, Ns = smooth(S), smooth(N)
    C = np.where(Ns>20, Ss/np.maximum(Ns,1), np.nan)
    net = np.nansum(Ss,0)/np.maximum(Ns.sum(0),1)
    C = np.where(np.isnan(C), net[None], C)
    return C

def features(days, avail, C):
    """for each loc,depth,day in `days`: idw, clim, persistence, gap, n_avail"""
    T = len(days); A = avail[:,:,days]; Vd = np.where(A, V[:,:,days], 0)
    idw = np.full((len(locs),5,T), np.nan); nav = np.zeros((len(locs),5,T))
    for j in range(5):
        num = W @ Vd[:,j,:]; den = W @ A[:,j,:].astype(float)
        idw[:,j,:] = np.where(den>0, num/np.maximum(den,1e-12), np.nan)
        nav[:,j,:] = (W>0).astype(float) @ A[:,j,:].astype(float)
    clim = C[:,:,doy[days]-1]
    per = np.full_like(idw, np.nan); gap = np.full_like(idw, 999.)
    last = np.full((len(locs),5), np.nan); lastt = np.full((len(locs),5), -10**6)
    for t in range(T):
        per[:,:,t] = last; gap[:,:,t] = np.minimum(t - lastt, 999)
        a = A[:,:,t]; last = np.where(a, V[:,:,days[t]], last); lastt = np.where(a, t, lastt)
    # IDW of anomalies from each station's own climatology, added back to the target's climatology
    Van = np.where(A, V[:,:,days] - clim, 0); ian = np.full_like(idw, np.nan)
    for j in range(5):
        num = W @ Van[:,j,:]; den = W @ A[:,j,:].astype(float)
        ian[:,j,:] = np.where(den>0, num/np.maximum(den,1e-12), np.nan)
    idwa = clim + np.where(np.isnan(ian), 0, ian)
    idw_f = np.where(np.isnan(idw), clim, idw); per_f = np.where(np.isnan(per), clim, per)
    return dict(idw=idw_f, clim=clim, per=per_f, gap=gap, nav=nav, idwa=idwa, noneigh=np.isnan(ian))

def featmat(F, sel, days):
    l, j, t = np.nonzero(sel)
    dd = doy[np.asarray(days)[t]]
    X = np.column_stack([F["idw"][l,j,t], F["clim"][l,j,t], F["per"][l,j,t], np.log1p(F["gap"][l,j,t]), F["nav"][l,j,t],
                         F["idwa"][l,j,t], np.array(DEPTHS)[j], np.sin(2*np.pi*dd/365), np.cos(2*np.pi*dd/365), XY[l,0]-XY[:,0].mean(), XY[l,1]-XY[:,1].mean()])
    return X, (l,j,t)

def run_lengths(mask_lj_t):
    out=[]
    for l in range(mask_lj_t.shape[0]):
        for j in range(5):
            m = mask_lj_t[l,j]; c=0
            for v in m:
                if v: c+=1
                elif c: out.append(c); c=0
            if c: out.append(c)
    return np.array(out)

def year_days(y): 
    d = np.nonzero((year==y) & (dates.dayofyear.values<=365))[0]; return d

def evaluate(target, donor, seeds=(0,1,2), rf=None, C=None):
    td = year_days(target); dd = year_days(donor)
    n = min(len(td), len(dd)); td, dd = td[:n], dd[:n]
    truth = OBS[:,:,td]                                   # cells we can score
    donor_miss = INST[:,:,dd] & ~OBS[:,:,dd]              # real outages in donor year (after install)
    masks = {}
    masks["replay"] = truth & donor_miss
    k = masks["replay"].sum()
    rl = run_lengths(donor_miss)
    res=[]
    for s in seeds:
        rng = np.random.default_rng(1000*target+10*donor+s)
        # random point
        cand = np.flatnonzero(truth); pick = rng.choice(cand, k, replace=False)
        m = np.zeros(truth.size, bool); m[pick]=True; masks[f"random_point_{s}"]=m.reshape(truth.shape)
        # random block: real outage lengths, random sensor and start
        m = np.zeros(truth.shape, bool)
        while (m & truth).sum() < k:
            Lr = int(rng.choice(rl)); l = rng.integers(len(locs)); j = rng.integers(5); t0 = rng.integers(0, max(1, n-Lr))
            m[l,j,t0:t0+Lr] = True
        masks[f"random_block_{s}"] = m & truth
    for name, m in masks.items():
        avail = np.zeros(OBS.shape, bool); avail[:,:,td] = truth & ~m
        F = features(td, avail, C)
        X, (l,j,t) = featmat(F, m, td)
        y = V[:,:,td][l,j,t]
        preds = {"climatology": F["clim"][l,j,t], "persistence": F["per"][l,j,t], "IDW": F["idw"][l,j,t], "IDW anomaly": F["idwa"][l,j,t], "boosted trees": rf.predict(X)}
        for meth, p in preds.items():
            e = p - y
            for dep in range(5):
                sel = j==dep
                res.append(dict(target=target, donor=donor, mask=name.rsplit("_",1)[0] if name!="replay" else "replay", seed=name, method=meth,
                                depth=DEPTHS[dep], n=int(sel.sum()), noneigh=int(F["noneigh"][l,j,t][sel].sum()), sse=float((e[sel]**2).sum()), missrate=k/truth.sum()))
    return res

def train_model(train_years, C, rate=0.345, seed=7):
    """model developed the 'standard' way: features computed under random point masking of training years"""
    Xs, ys = [], []
    rng = np.random.default_rng(seed)
    for y in train_years:
        td = year_days(y); truth = OBS[:,:,td]
        m = truth & (rng.random(truth.shape) < rate)
        avail = np.zeros(OBS.shape, bool); avail[:,:,td] = truth & ~m
        F = features(td, avail, C); X,(l,j,t) = featmat(F, m, td)
        Xs.append(X); ys.append(V[:,:,td][l,j,t])
    mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    return mdl.fit(np.vstack(Xs), np.concatenate(ys))

if __name__ == "__main__":
    targets = [2012, 2013, 2014, 2015]; pool = [2011, 2012, 2013, 2014, 2015]
    allres=[]; t0=time.time()
    for tg in targets:
        train_years = [y for y in range(2011, 2016) if y != tg]
        train_days = np.concatenate([year_days(y) for y in range(2007, 2017) if y != tg])
        C = climatology(train_days)
        rf = train_model(train_years, C)
        for dn in [y for y in pool if y != tg]:
            allres += evaluate(tg, dn, rf=rf, C=C)
            print(f"target {tg} donor {dn} done ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(allres).to_pickle("mask_results.pkl")
