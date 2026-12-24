"""Why do our EOSs miss R = 10 km stars?  python compact.py test | A | B | C   (iota, SLURM)
A: prior of the sampler (6 free c_s^2 nodes, uniform in mu on [mu(1.1 n_s), 2.6 GeV], c_max ~ U[0,1]); B: same constraints, c_max = 1 and the nodes
crowded towards the star's densities; C: soft plateau from 1.1 n_s, then c_s^2 = c_stiff: the smallest radii. pQCD window widened (3 % in p, 4 % in n)."""
import glob, json, sys, time
import numpy as np
from multiprocessing import get_context
Pool = get_context('fork').Pool
E = "/mnt/rafast/miler/EOS/"; OUT = "/mnt/rafast/miler/rns_grid/surface/compact_"
NS, U, MSUN = 0.16, 1.3234e-6, 1.476625                    # fm^-3; MeV/fm^3 -> km^-2; km
MASS = np.array([1.12, 1.4, 1.44, 1.8, 1.937, 2.073])
NLOW, NMU = 107, 600

def pools():
    import h5py
    low, end = [], []
    for v in ("pqcd_v1", "pqcd_v2"):
        for f in sorted(glob.glob(E + v + "/h5/*.h5")):
            with h5py.File(f) as h:
                for k in h:
                    g = h[k]["EOS"]; a = np.stack([g[c][()] for c in ("mu", "n", "p", "e", "cs2")])
                    if a[0].max() > 100: a[0] /= 1000.0
                    j = NLOW + NMU - 2                     # the row at 2.6 GeV
                    low.append(a[:, :NLOW]); end.append((h[k]["params/X"][0], a[1, j], a[2, j], a[0, j], h[k]["params/cs2_nodes"][-1]))
    return np.array(low), np.array(end)

def enthalpy(e, p):
    dl = np.diff(np.log(p)); g = p / (e + p)
    return np.concatenate([[0], np.cumsum(0.5 * (g[1:] + g[:-1]) * dl)])

X = np.linspace(np.sqrt(1 - 1e-4), 0, 420)                  # h = h_c x^2
def sequence(e, p, nc=48):
    """M [Msun], R [km], central row index (float) of nc stars, all integrated at once in the enthalpy."""
    h = enthalpy(e, p); lh, le, lp = np.log(h[1:]), np.log(e[1:] * U), np.log(p[1:] * U)
    lo = np.interp(150.0, e, h); hi = np.interp(4000.0, e, h)
    hc = np.geomspace(lo, hi, nc)
    f = lambda H: (np.exp(np.interp(np.log(np.maximum(H, 1e-12)), lh, le)), np.exp(np.interp(np.log(np.maximum(H, 1e-12)), lh, lp)))
    ec, pc = f(hc)
    d = 1e-4 * hc; r2 = 3 * d / (2 * np.pi * (ec + 3 * pc)); m = 4 * np.pi / 3 * ec * r2**1.5
    def rhs(H, r2, m):
        ee, pp = f(H); r = np.sqrt(r2); a = -2 * r2 * (r - 2 * m) / (m + 4 * np.pi * r2 * r * pp)
        return a, 2 * np.pi * r * ee * a
    for a, b in zip(X, X[1:]):
        H0, H1, Hm = hc * a * a, hc * b * b, hc * (0.5 * (a + b)) ** 2; dH = 1.0
        # RK4 in x: dy/dx = dy/dh * 2 x h_c
        k = b - a; s = lambda x, y: tuple(2 * x * hc * q for q in rhs(hc * x * x, *y))
        k1 = s(a, (r2, m)); k2 = s(.5 * (a + b), (r2 + .5 * k * k1[0], m + .5 * k * k1[1])); k3 = s(.5 * (a + b), (r2 + .5 * k * k2[0], m + .5 * k * k2[1]))
        k4 = s(b, (r2 + k * k3[0], m + k * k3[1])) if b > 0 else k3
        w = (1, 2, 2, 1); r2 = r2 + k / 6 * sum(c * q[0] for c, q in zip(w, (k1, k2, k3, k4))); m = m + k / 6 * sum(c * q[1] for c, q in zip(w, (k1, k2, k3, k4)))
    return m / MSUN, np.sqrt(r2), hc, h

def star(job):
    """M_TOV, radii at MASS, number of branches, (mu, n, p) at the centre of the TOV star, c_s^2 averaged over density ranges."""
    mu, n, p, e, c = job
    M, R, hc, h = sequence(e, p)
    d = np.diff(M); up = d > 0; first = np.argmax(~up) if (~up).any() else len(d)
    br = 1 + int(M.max() > M[first] + 1e-3)                  # a later, higher maximum: second stable branch
    y = M[first - 1:first + 2]; mt = M[first] if first in (0, len(M) - 1) else max(M[first], y[1] + (y[2] - y[0]) ** 2 / (8 * (2 * y[1] - y[0] - y[2])))
    out = np.full(len(MASS), np.nan); ok = (MASS <= mt) & (MASS >= M[0]); out[ok] = np.interp(MASS[ok], M[:first + 1], R[:first + 1])
    q = [np.interp(hc[first], h, x) for x in (mu, n, p)]
    x = n / NS; cs = [np.mean(np.interp(np.linspace(a, b, 20), x, c)) for a, b in ((1.1, 2), (2, 3), (3, 4), (4, 6))]
    return [mt, *out, br, *q, *cs]

def build(low, m, cs, nmu=NMU):
    """rows of one EOS: crust and low part, then c_s^2(mu) linear between the nodes (m, cs)."""
    g = np.linspace(m[0], m[-1], nmu); return finish(low, g, np.interp(g, m, cs))

def finish(low, g, c):
    c = np.maximum(c, 1e-6); a, b = c[:-1], c[1:]; dd = b - a
    inv = np.where(np.abs(dd) > 1e-9 * (a + b), np.log(b / a) / np.where(dd == 0, 1, dd), 1 / a)
    ln = np.concatenate([[0], np.cumsum(inv * np.diff(g) / (0.5 * (g[1:] + g[:-1])))]); n = low[1, -1] * np.exp(ln)
    dl = np.diff(ln); k = np.where(dl > 1e-9, np.diff(n) / np.where(dl == 0, 1, dl), n[1:])
    p = low[2, -1] + np.concatenate([[0], np.cumsum(k * np.diff(g) * 1000)]); e = -p + 1000 * g * n
    return np.concatenate([low, np.stack([g, n, p, e, c])[:, 1:]], 1)

def sample(job):
    kind, seed, seconds = job
    rng = np.random.default_rng(seed); t0, tried, keep = time.time(), 0, []
    B, G = 1500, np.linspace(0, 1, 301)
    while time.time() - t0 < seconds:
        i = rng.integers(len(LOW), size=B); L = LOW[i]; m0, n0, p0, c0 = L[:, 0, -1], L[:, 1, -1], L[:, 2, -1], L[:, 4, -1]
        lx = rng.uniform(-np.log(2), np.log(2), B); nt, pt, ct = (np.polyval(q, lx) for q in FITS)
        u = rng.random((B, 6)); u = u if kind == "A" else u ** 3
        cm = rng.random(B) if kind == "A" else np.ones(B)
        m = np.concatenate([m0[:, None], m0[:, None] + np.sort(u, 1) * (2.6 - m0)[:, None], np.full((B, 1), 2.6)], 1)
        cs = np.concatenate([c0[:, None], rng.random((B, 6)) * cm[:, None], ct[:, None]], 1); tried += B
        g = m0[:, None] + (2.6 - m0)[:, None] * (G if kind == "A" else G**2); c = np.stack([np.interp(g[k], m[k], cs[k]) for k in range(B)]); c = np.maximum(c, 1e-6)
        a, b = c[:, :-1], c[:, 1:]; dd = b - a; inv = np.where(np.abs(dd) > 1e-9 * (a + b), np.log(b / a) / np.where(dd == 0, 1, dd), 1 / a)
        ln = np.cumsum(inv * np.diff(g, axis=1) / (0.5 * (g[:, 1:] + g[:, :-1])), 1); ln = np.concatenate([np.zeros((B, 1)), ln], 1)
        with np.errstate(over="ignore", invalid="ignore"):
            n = n0[:, None] * np.exp(np.minimum(ln, 50)); p = p0 + np.sum(np.diff(n, axis=1) / np.maximum(np.diff(ln, axis=1), 1e-12) * np.diff(g, axis=1), 1) * 1000
        for k in np.nonzero((np.abs(n[:, -1] / nt - 1) < .04) & (np.abs(p / pt - 1) < .03))[0]:
            if kind == "A": keep.append(star(build(L[k], m[k], cs[k])) + list(m[k]) + list(cs[k]))
            else: gg = m0[k] + (2.6 - m0[k]) * np.linspace(0, 1, NMU) ** 2; keep.append(star(finish(L[k], gg, np.interp(gg, m[k], cs[k]))) + list(m[k]) + list(cs[k]))
    return tried, keep

def kk(q, x):
    """can (mu, n, p) be joined to pQCD at 2.6 GeV with 0 <= c_s^2 <= 1 (Komoltsev & Kurkela 2022)?"""
    nt, pt = np.polyval(FITS[0], x), np.polyval(FITS[1], x); mu, n, p = q; d = pt - p; w = 1000 * (2.6**2 - mu**2) / 2
    return n * 2.6 / mu <= nt and w * n / mu <= d <= w * nt / 2.6

def corner(job):
    i, soft, nb, stiff = job; L = LOW[i]; mu0, n0 = L[0, -1], L[1, -1]
    mub = mu0 * (nb * NS / n0) ** soft; w = 0.002
    g = np.unique(np.concatenate([np.linspace(mu0, mub + 2 * w, 200), np.linspace(mub + 2 * w, 2.6, 900)]))
    c = np.interp(g, [mu0, mu0 + 1e-3, mub, mub + w], [L[4, -1], soft, soft, stiff]) if mub > mu0 + 1e-3 else np.interp(g, [mu0, mu0 + w], [L[4, -1], stiff])
    a = finish(L, g, c); k = a[1] < 60; r = star(a[:, k])
    return [r[0], *r[1:1 + len(MASS)], r[1 + len(MASS)], float(any(kk(r[2 + len(MASS):5 + len(MASS)], x) for x in np.linspace(-np.log(2), np.log(2), 9))), r[3 + len(MASS)] / NS, soft, nb, stiff, L[2, -1]]

if __name__ == "__main__":
    LOW, END = pools(); FITS = [np.polyfit(np.log(END[:, 0]), END[:, k], 5) for k in (1, 2, 4)]
    w = sys.argv[1]; print(w, len(LOW), "pool EOSs; mu at the matching row", END[:, 3].min(), END[:, 3].max(), "; fit residuals n, p:", *(np.std(np.polyval(FITS[k], np.log(END[:, 0])) / END[:, k + 1] - 1) for k in (0, 1)))
    print("X = 1/2, 1, 2: n", np.polyval(FITS[0], np.log([.5, 1, 2])).round(2), "p", np.polyval(FITS[1], np.log([.5, 1, 2])).round(0), "1.1 n_s: mu", np.quantile(LOW[:, 0, -1], (0, .5, 1)), "p", np.quantile(LOW[:, 2, -1], (0, .5, 1)))
    if w == "test":
        import h5py
        c = {}
        for l in open(E + "pqcd_v1/tov_cache.jsonl"): r = json.loads(l); c[r["source"]] = r["result"]
        for s in list(c)[:12]:
            f, k = s.split(":")
            with h5py.File(E + "pqcd_v1/h5/" + f) as h: a = np.stack([h[k]["EOS"][q][()] for q in ("mu", "n", "p", "e", "cs2")])
            t = time.time(); r = star(a); print(s, "M_TOV %.4f / %.4f  R_1.4 %.3f / %.3f km" % (r[0], c[s]["M_TOV"], r[2], c[s]["R_1p4"]), "branches", r[1 + len(MASS)], "%.0f ms" % (1e3 * (time.time() - t)))
        t = time.time(); n, k = sample(("A", 1, 20)); print("A:", n, "tried,", len(k), "accepted in", round(time.time() - t), "s"); t = time.time(); n, k = sample(("B", 1, 20)); print("B:", n, "tried,", len(k), "accepted in", round(time.time() - t), "s")
        o = np.argsort(LOW[:, 2, -1]); print(corner((o[len(o) // 2], .05, 1.8, 1.0)))
    elif w in "AB":
        with Pool(20) as P: r = P.map(sample, [(w, 1000 * (w == "B") + 100 * int(sys.argv[3]) + s, float(sys.argv[2])) for s in range(20)], chunksize=1)
        a = np.array([x for _, k in r for x in k]); np.savez(OUT + w + sys.argv[3] + ".npz", d=a, tried=sum(n for n, _ in r)); print("tried", sum(n for n, _ in r), "accepted", len(a), "M_TOV >= 2:", (a[:, 0] >= 2).sum())
    else:
        o = np.argsort(LOW[:, 2, -1]); ids = [o[int(q * (len(o) - 1))] for q in (0, .25, .5, .75, 1)]
        J = [(i, s, nb, st) for i in ids for s in (.01, .05, .1, .2) for nb in np.arange(1.1, 4.4, .15) for st in (.5, .6, .7, .8, 1.0)]
        with Pool(20) as P: a = np.array(P.map(corner, J, chunksize=8))
        np.savez(OUT + "C.npz", d=a); print(len(a), "EOSs, M_TOV >= 2:", (a[:, 0] >= 2).sum())
