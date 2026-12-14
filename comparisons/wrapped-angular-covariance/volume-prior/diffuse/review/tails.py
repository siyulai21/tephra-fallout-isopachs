"""Post-comparison audit of the apparent zeros in the directional switches.

Assumes the established strict log-concavity of the centre-mixture density
after Gaussian convolution. All reported roots and CDFs are numerical.
"""
from scipy.optimize import brentq
from scipy.special import log_ndtr
from direct import MASKS, OUT, S, SIGMA2, SHIFTS, np, shapes, product, csv

centres = np.loadtxt(OUT/"prior.csv")
rows = []
for scale, seed in product((2500, 625, 1875), (72437, 191411, 333667)):
    mu, V, masks = shapes(seed, scale)
    delta = np.log(V[1]/V[0])
    for mode, keep in zip(MASKS, masks, strict=True):
        sd = S/np.sqrt(keep.sum())
        d = mu[1,keep]-mu[0,keep]
        assert np.std(d)>0 and delta!=0.
        def density(x):
            return np.log(np.mean(np.exp(-.5*(x-centres)**2/(SIGMA2+sd**2))))
        def odds_difference(x):
            return density(x+delta)-density(x)
        t0 = brentq(odds_difference, min(centres)-2.,max(centres)+2.)
        for truth,j in product((0,1),range(3)):
            name = ("small","reference","large")[j]
            t = (truth-1.)*d.mean()+np.log(V[0])-SHIFTS[j]
            z0 = (t0-t)/sd
            lo,hi = odds_difference(t-14.*sd),odds_difference(t+14.*sd)
            agree = np.sign(lo)==np.sign(hi)
            assert bool(agree)==bool(abs(z0)>14.)
            rows.append(dict(scale=scale,layout=seed,mask=mode,truth=truth,prior=name,
                             shift0=t, root=t0, z_cross=z0,left_delta=lo,right_delta=hi,
                             inside=int(not agree),other_log10_upper=log_ndtr(-abs(z0))/np.log(10.)))
with (OUT/"tails.csv").open("x") as f:
    w = csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print("rows",len(rows),"inside ±14",sum(x["inside"] for x in rows))
print("closest crossing",min(rows,key=lambda x:abs(x["z_cross"])))
print("smallest endpoint magnitude",min(min(abs(x["left_delta"]),abs(x["right_delta"])) for x in rows))
print("one-tail log10 bound at 14",log_ndtr(-14.)/np.log(10.))
for m in ("small","reference","large"):
    sub=[abs(x["z_cross"]) for x in rows if x["scale"]==2500 and x["prior"]==m]
    print("2500 km absolute crossing",m,min(sub),max(sub))
