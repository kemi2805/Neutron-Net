import csv, glob, math, numpy as np, h5py
D = "/mnt/rafast/miler/rns_grid/surface/"; MASS = np.array([1.12, 1.4, 1.44, 1.8, 1.937, 2.073]); nm = len(MASS)
def fam(fs):
    mt, R = [], []
    for f in fs:
        with h5py.File(D + f + ".h5") as h:
            a = h["ht"][()]; mt += list(h["M_TOV"][()])
        for t in a:
            n = np.argmax(t[:, 0]) + 1; R.append([np.interp(m, t[:n, 0], t[:n, 1]) if t[0, 0] <= m <= t[n - 1, 0] else np.nan for m in MASS])
    return np.array(mt), np.array(R), None
def mc(w):
    d = np.concatenate([np.load(f)["d"] for f in sorted(glob.glob(D + f"compact_{w}[0-9].npz"))]); d = d[(d[:, 1 + nm] == 1) & (d[:, 0] >= 1.94)]
    return d[:, 0], d[:, 1:1 + nm], d[:, 5 + nm:9 + nm]
S = {"pQCD families": fam(["pqcd1", "pqcd2", "pqcd1low", "pqcd2low"]), "EOS/106": fam(["eos106"]), "A sampler prior": mc("A"), "B more nodes": mc("B")}
for n, (mt, R, cs) in S.items():
    print(f"\n== {n}: {len(mt)} EOSs, M_TOV {mt.min():.3f}-{mt.max():.3f}, median {np.median(mt):.2f}")
    for lo in (1.94, 2.0, 2.2):
        k = mt >= lo
        if k.sum() > 50 and (lo > 1.95 or mt.min() < 1.96): print(f"  M_TOV >= {lo}: {k.sum():6d} EOSs; R(1.44) min {np.nanmin(R[k, 2]):.2f} 0.1% {np.nanquantile(R[k, 2], .001):.2f} 1% {np.nanquantile(R[k, 2], .01):.2f} median {np.nanmedian(R[k, 2]):.2f} | R(1.937) min {np.nanmin(R[k, 4]):.2f} 0.1% {np.nanquantile(R[k, 4], .001):.2f} 1% {np.nanquantile(R[k, 4], .01):.2f} median {np.nanmedian(R[k, 4]):.2f}")
box = [("J1614 Mauviard 26", 4, 10.06, .87, 1.25), ("J0614 Mauviard 25", 2, 10.29, .86, 1.01), ("J0614 Miller 26", 2, 11.157, 1.274, 1.608), ("J1231 Qi 25", 0, 9.91, .86, .88), ("J1231 Salmi 24", 0, 12.6, .33, .31), ("Aql X-1", 3, 10.2, .912, 1.945),
       ("J0437 Choudhury 24", 1, 11.36, .63, .95), ("J0437 Stammler 26", 1, 11.35, .39, .40), ("J0437 Miller 26", 1, 13.892, 2.069, 1.25), ("J0030 Miller 19", 2, 13.02, 1.06, 1.24), ("J0740 Salmi 24", 5, 12.49, .88, 1.28), ("J0740 Huang 26", 5, 11.59, .57, .64)]
print("\n% of EOSs inside the 68 % radius interval at the central mass; [distance from the measured R to the EOSs' 1 % quantile in units of the upper error]")
print("%-20s" % "" + " | ".join("%-27s" % c for c in ("families, M_TOV>=2.2", "families, >=2.0", "A >=2.0", "B >=2.0", "EOS/106")))
for n, j, r, a, b in box:
    o = []
    for f, lo in (("pQCD families", 2.2), ("pQCD families", 2.0), ("A sampler prior", 2.0), ("B more nodes", 2.0), ("EOS/106", 2.0)):
        mt, R, _ = S[f]; x = R[mt >= lo, j]; x = x[np.isfinite(x)]; o.append("%5.1f %% below R: %.3f %% [%+.1f]" % (100 * np.mean((x > r - a) & (x < r + b)), 100 * np.mean(x < r), (np.quantile(x, .01) - r) / b))
    print("%-20s" % n + " | ".join("%-27s" % q for q in o))
print("\nmean c_s^2 over 1.1-2, 2-3, 3-4, 4-6 n_s (M_TOV >= 2.0)")
for n in ("A sampler prior", "B more nodes"):
    mt, R, cs = S[n]; k = mt >= 2.0
    for t, q in (("all", k), ("R(1.44) < 11.3 km", k & (R[:, 2] < 11.3)), ("R(1.44) < 10.8 km", k & (R[:, 2] < 10.8)), ("R(1.44) > 13 km", k & (R[:, 2] > 13))):
        if q.sum(): print("  %-18s %-20s %6d EOSs (%.3f %%) c_s^2" % (n, t, q.sum(), 100 * q.sum() / k.sum()), cs[q].mean(0).round(3), "M_TOV median %.2f" % np.median(mt[q]))
d = np.load(D + "compact_C.npz")["d"]; print("\nC: soft plateau then stiff;", len(d), "EOSs")
for st in (1.0, .8, .7, .6, .5):
    for lo in (2.0, 2.2):
        k = (d[:, 0] >= lo) & (d[:, 1 + nm] == 1) & (d[:, 2 + nm] == 1) & (d[:, 6 + nm] <= st + 1e-9); s = "  c_s^2 <= %.1f, M_TOV >= %.1f: %4d EOSs;" % (st, lo, k.sum())
        for j in (0, 2, 3, 4, 5):
            x = np.where(k, d[:, 1 + j], np.nan)
            if np.isfinite(x).any(): i = np.nanargmin(x); s += " R(%.2f) >= %.2f (c %.2f to %.1f n_s, M_TOV %.2f)" % (MASS[j], x[i], d[i, 4 + nm], d[i, 5 + nm], d[i, 0])
        print(s)
mt = S["A sampler prior"][0]; Phi = np.vectorize(lambda x: .5 * (1 + math.erf(x / 2**.5)))
print("\nweights in the sampler prior (M_TOV >= 1.94 kept): share of M_TOV < 2.0, 2.0-2.2, 2.2-2.35, > 2.35")
up = 1 - Phi((mt - 2.24) / np.where(mt > 2.24, .07, .11))
for n, w in (("no weight", np.ones(len(mt))), ("J0740 2.08+-0.07", Phi((mt - 2.08) / .07)), ("J0740 + GW170817 upper limit 2.24 +0.07-0.11", Phi((mt - 2.08) / .07) * up), ("J0740 + J0952 2.35+-0.11", Phi((mt - 2.08) / .07) * Phi((mt - 2.35) / .11)), ("all three", Phi((mt - 2.08) / .07) * Phi((mt - 2.35) / .11) * up)):
    print("  %-46s" % n, [round(100 * float(w[(mt >= a) & (mt < b)].sum() / w.sum()), 1) for a, b in ((1.9, 2.0), (2.0, 2.2), (2.2, 2.35), (2.35, 9))], "effective EOSs %.0f %%" % (100 * w.sum()**2 / (w**2).sum() / len(w)), "median M_TOV %.2f" % np.interp(.5, np.cumsum(w[np.argsort(mt)]) / w.sum(), np.sort(mt)))
for n in ("pQCD families",):
    m = S[n][0]; o = m[:2000]; print("  old families (>= 2.2): share above 2.24+0.07:", round(100 * np.mean(o > 2.31), 1), "%; above 2.4:", round(100 * np.mean(o > 2.4), 1), "%; with the new EOSs:", round(100 * np.mean(m > 2.31), 1), round(100 * np.mean(m > 2.4), 1))
