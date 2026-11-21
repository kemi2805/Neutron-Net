import json, glob, itertools
import numpy as np
R = "reports/phase7/round3/engine"
def load(pop):
    rel = []
    for f in sorted(glob.glob(f"{R}/{pop}_s?/relations.jsonl")):
        rel += [r for r in map(json.loads, open(f).read().splitlines()) if not r.get("skipped")]
    return rel
def sc(r, m, key=None):
    if r is None or m >= len(r["levels"]): return np.inf
    s = r["levels"][m].get(key or ("test" if m == 0 else "measured")); return s["robust"] if s else np.inf
def best(rel, m, key=None):
    b = {}
    for r in rel:
        k = frozenset(r["subset"]); v = sc(r, m, key)
        if k not in b or v < b[k][0]: b[k] = (v, r)
    return b
def sub_best(b, k):
    v = np.inf
    for j in range(3, len(k)):
        for s in itertools.combinations(sorted(k), j):
            fs = frozenset(s)
            if fs in b: v = min(v, b[fs][0])
    return v
lab = lambda r: f"{r['dep']}({', '.join(r['inputs'])})"
P = {p: load(p) for p in ("pqcd", "eos106", "three")}
B = {p: {m: best(P[p], m) for m in (0, 1, 2)} for p in P}
BF = {p: best(P[p], 1, "from_features") for p in P}
def flags(k):
    f = []
    if k & {"M", "R"}: f.append("norm")
    if "M0_M" in k: f.append("M0")
    if "Rpc" in k: f.append("Rpc")
    return ",".join(f)
def tr(r, pairs=("eos106→pqcd", "pqcd→eos106")):
    out = []
    for t in (r or {}).get("transfer", []):
        if f"{t['fit']}→{t['eval']}" in pairs and t.get("m0"):
            out.append(f"{t['fit'][:3]}→{t['eval'][:3]} {100*t['m0']['robust']:.3f}({100*t['m0']['bias']:+.3f})/{100*(t.get('m1') or {}).get('robust', np.nan):.3f}")
    return " ".join(out)
# A: m = 0, minimal or >= 2x tighter than every proper subset, in both populations (Rpc: EOS/106 only)
print("A. m = 0: relations at least 2x tighter than any of their proper subsets, below 0.1 % (pQCD | EOS/106 | three families: transfer m0(bias)/m1)")
rows = []
for k in set(B["pqcd"][0]) | set(B["eos106"][0]):
    vp = B["pqcd"][0].get(k, (np.inf, None)); ve = B["eos106"][0].get(k, (np.inf, None))
    gp = sub_best(B["pqcd"][0], k) / vp[0] if np.isfinite(vp[0]) else 0
    ge = sub_best(B["eos106"][0], k) / ve[0] if np.isfinite(ve[0]) else 0
    ok_p = vp[0] < 1e-3 and gp >= 2; ok_e = ve[0] < 1e-3 and ge >= 2
    if (ok_p and ok_e) or ("Rpc" in k and ok_e):
        rows.append((max(vp[0] if "Rpc" not in k else 0, ve[0]), k, vp, ve, gp, ge))
for _, k, vp, ve, gp, ge in sorted(rows, key=lambda t: t[0]):
    r = (vp[1] or ve[1]); t3 = B["three"][0].get(k, (np.inf, None))[1]
    print(f"  {len(k)} {lab(ve[1] if ve[1] else r):40s} pQCD {100*vp[0]:.4f} (x{gp:.1f}) | EOS/106 {100*ve[0]:.4f} (x{ge:.1f}) | {flags(k):9s} | {tr(t3)}")
print(f"  ({len(rows)} relations)")
# B: m = 1: one EOS number brings a relation below 0.1 % that is not below 0.1 % at m = 0, in both populations, and its m = 1 is 2x tighter than its m = 1 proper subsets
print("\nB. m = 1: universal plus one EOS number below 0.1 %, not below 0.1 % without it; minimal at m = 1 (pQCD | EOS/106 | features | three families)")
rows = []
for k in set(B["pqcd"][1]) & set(B["eos106"][1]):
    vp, ve = B["pqcd"][1][k], B["eos106"][1][k]
    if max(vp[0], ve[0]) < 1e-3 and min(B["pqcd"][0][k][0], B["eos106"][0][k][0]) >= 1e-3:
        if sub_best(B["pqcd"][1], k) / vp[0] >= 2 and sub_best(B["eos106"][1], k) / ve[0] >= 2:
            rows.append((max(vp[0], ve[0]), k, vp, ve))
for _, k, vp, ve in sorted(rows, key=lambda t: t[0]):
    r = vp[1]; zf = ", ".join(f"{n} {c:+.2f}" for n, c in r["levels"][1].get("zeta_features", [[]])[0][:2])
    t3 = B["three"][1].get(k, (np.inf, None))[1]
    print(f"  {len(k)} {lab(r):34s} m0 {100*B['pqcd'][0][k][0]:.3f}/{100*B['eos106'][0][k][0]:.3f} → m1 {100*vp[0]:.4f}/{100*ve[0]:.4f} | feat {100*BF['pqcd'][k][0]:.3f}/{100*BF['eos106'][k][0]:.3f} | {flags(k):7s} | ζ~ {zf} | {tr(t3)}")
print(f"  ({len(rows)} relations)")
# counts of minimal relations, both populations
print("\nC. minimal relations (no proper subset below the threshold), both populations / pQCD / EOS/106:")
for m in (0, 1, 2):
    for th in (1e-2, 1e-3, 1e-4):
        c = {}
        for p in ("pqcd", "eos106"):
            b = B[p][m]; tight = {k for k, (v, _) in b.items() if v < th}
            c[p] = {k for k in tight if not any(o < k for o in tight)}
        both = {k for k in c["pqcd"] if k in c["eos106"]}
        print(f"  m={m} < {100*th:g} %: {len(both)} / {len(c['pqcd'])} / {len(c['eos106'])}")

print("\nD. minimal at m = 0 below 0.1 % in both populations, by size and class:")
c = {}
for p in ("pqcd", "eos106"):
    b = B[p][0]; tight = {k for k, (v, _) in b.items() if v < 1e-3}
    c[p] = {k for k in tight if not any(o < k for o in tight)}
both = sorted({k for k in c["pqcd"] if k in c["eos106"]}, key=lambda k: max(B["pqcd"][0][k][0], B["eos106"][0][k][0]))
for k in both:
    r = B["pqcd"][0][k][1]
    print(f"  {len(k)} {lab(r):36s} {100*B['pqcd'][0][k][0]:.4f} / {100*B['eos106'][0][k][0]:.4f}  {flags(k)}")
rpc = sorted([k for k in c["eos106"] if "Rpc" in k], key=lambda k: B["eos106"][0][k][0])
print(f"  + {len(rpc)} minimal with the circumferential ratio (EOS/106 only):", ", ".join(f"{lab(B['eos106'][0][k][1])} {100*B['eos106'][0][k][0]:.4f}" for k in rpc[:12]))
k = frozenset({"M0_M", "chi", "Ibar", "TW", "C"})
for p in ("pqcd", "eos106", "three"):
    if k in B[p][0]:
        r = B[p][0][k][1]; lv = r["levels"]
        print(f"\n  {p}: {lab(r)} m0 test {lv[0]['test']} | floor {r['floor']} | m1 {100*sc(r,1):.5f} | transfer: {tr(r, ('eos106→pqcd','pqcd→eos106','pqcd_v1→pqcd_v2'))}")
