import pandas as pd, numpy as np, statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
L = pd.read_pickle("long.pkl").sort_values(["Location","Depth","Date"])
# 1. outage run lengths
def runs(s):
    m = s.values; out=[]; c=0
    for v in m:
        if v: c+=1
        elif c: out.append(c); c=0
    if c: out.append(c)
    return out
rl = np.concatenate([runs(g.miss) for _,g in L.groupby(["Location","Depth"])])
print("outages:", len(rl), " median length %d d, mean %.1f d, 90th pct %d d, max %d d" % (np.median(rl), rl.mean(), np.percentile(rl,90), rl.max()))
print("share of missing days in outages >30 d: %.2f" % (rl[rl>30].sum()/rl.sum()))
# 2. persistence: P(miss_t | miss_t-1)
L["lag"] = L.groupby(["Location","Depth"]).miss.shift(1)
p = L.dropna(subset=["lag"])
print("P(miss)=%.3f  P(miss|miss yesterday)=%.3f  P(miss|ok yesterday)=%.3f" % (p.miss.mean(), p[p.lag==True].miss.mean(), p[p.lag==False].miss.mean()))
# 3. co-failure across depths at same node-day
w = L.pivot_table(index=["Location","Date"], columns="Depth", values="miss", aggfunc="first").dropna()
k = w.sum(axis=1)
print("node-days with any missing:", (k>0).sum(), " of which ALL 5 depths missing: %.2f" % ((k==5).sum()/(k>0).sum()))
# expectation under independence with same per-depth rates
pr = w.mean().values; print("  if independent, P(all 5 | any) would be %.4f" % (np.prod(pr)/(1-np.prod(1-pr))))
# 4. co-failure across nodes (network-wide outages)
day = L.groupby("Date").miss.mean()
print("days with >90%% of sensors missing: %d ; days with <10%% missing: %d ; of %d days" % ((day>0.9).sum(), (day<0.1).sum(), len(day)))
# 5. wetness dependence: network mean VW (same depth, same day, from observed sensors) as anomaly vs DOY-depth climatology
obs = L[~L.miss]
net = obs.groupby(["Date","Depth"]).VW.mean().rename("netVW").reset_index()
L = L.merge(net, on=["Date","Depth"], how="left")
L["doy"]=L.Date.dt.dayofyear
clim = L.groupby(["Depth","doy"]).netVW.mean().rename("climVW")
L = L.join(clim, on=["Depth","doy"]); L["wetanom"]=L.netVW-L.climVW
# also wetness change (rain proxy): 3-day rise in network VW at 30cm
n30 = net[net.Depth==30].set_index("Date").netVW.sort_index()
rise = (n30 - n30.shift(3)).rename("rise30")
L = L.join(rise, on="Date")
M = L.dropna(subset=["wetanom","rise30"]).copy()
M["miss_i"]=M.miss.astype(int); M["month"]=M.month.astype(str); M["year"]=M.year.astype(str); M["Depth"]=M.Depth.astype(str)
rng = np.random.default_rng(1); S = M.sample(120000, random_state=1)
for col in ["wetanom","rise30"]:
    S[col+"_z"]=(S[col]-S[col].mean())/S[col].std()
null = smf.logit("miss_i ~ 1", S).fit(disp=0)
full = smf.logit("miss_i ~ C(month)+C(year)+C(Depth)+C(Location)+C(Version)+wetanom_z+rise30_z", S).fit(disp=0, maxiter=200)
lr = 2*(full.llf-null.llf); dfd = full.df_model
print("\nLR test full vs intercept-only: chi2=%.0f df=%d p=%.1e" % (lr, dfd, stats.chi2.sf(lr, dfd)))
# drop-one LR tests per factor group
groups = {"month":"C(month)","year":"C(year)","depth":"C(Depth)","location":"C(Location)","version":"C(Version)","wetness anomaly":"wetanom_z","3-day wetting":"rise30_z"}
terms = list(groups.values())
for name, t in groups.items():
    f = "miss_i ~ " + "+".join(x for x in terms if x!=t)
    red = smf.logit(f, S).fit(disp=0, maxiter=200)
    lr = 2*(full.llf-red.llf); df = full.df_model-red.df_model
    print("  %-16s chi2=%8.1f df=%2d p=%.1e" % (name, lr, df, stats.chi2.sf(lr, df)))
for c in ["wetanom_z","rise30_z","C(Version)[T.TE]"]:
    print("  OR %-18s %.2f (95%% CI %.2f-%.2f)" % (c, np.exp(full.params[c]), *np.exp(full.conf_int().loc[c])))
mo = {k:v for k,v in full.params.items() if k.startswith("C(month)")}
print("  month ORs vs Jan: min %.2f max %.2f" % (np.exp(min(mo.values())), np.exp(max(mo.values()))))
lo = [v for k,v in full.params.items() if k.startswith("C(Location)")]
print("  location ORs: 5th-95th pct %.2f-%.2f" % tuple(np.exp(np.percentile(lo,[5,95]))))
print("  pseudo R2 %.3f" % full.prsquared)
L.to_pickle("long2.pkl")
