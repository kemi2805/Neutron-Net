"""Counts behind PHASE7 §31: in how many families the drift with M_TOV agrees. Run from the repository root."""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
T = json.loads((R / "trend/mtov_trend.json").read_text())["relations"]
G = {(r["dep"], tuple(r["inputs"])): r["groups"] for r in json.loads((R / "groups/mtov_groups.json").read_text())["relations"]}
fams = ["pqcd_v1", "pqcd_v2", "pqcd_low1", "pqcd_low2", "eos106"]
nm = lambda r: f"{r['dep']}({','.join(r['inputs'])})"
for n in (2, 3, 4):
    K = [r for r in T if len(r["inputs"]) == n]
    agree, exc = 0, []
    for r in K:
        s = np.array([r["families"][f]["slope"] for f in fams]); z = s / np.array([r["families"][f]["se"] for f in fams])
        ok = (np.sign(s) == np.sign(s[0])).all() and (abs(z) > 3).all()
        agree += ok
        exc += [] if ok else [nm(r) + " z=" + "/".join(f"{x:+.0f}" for x in z)]
    off = np.array([100 * r["offset"]["measured"] for r in K]); pr = np.array([100 * r["offset"]["predicted"] for r in K])
    print(f"\n{n} inputs: {len(K)} relations; same sign and > 3 s.e. in all 5 families: {agree}")
    print("  per-EOS offset of the new EOSs |%|: median {:.3f}, range {:.3f}-{:.3f}; above 0.05: {}".format(
        np.median(abs(off)), abs(off).min(), abs(off).max(), [f"{nm(r)} {o:+.2f}" for r, o in zip(K, off) if abs(o) > .05 and n > 2]))
    print("  measured / continued line: median {:.2f}, range {:.2f}-{:.2f}".format(*np.quantile(off / pr, [.5, 0, 1])))
    if n == 2:
        print("  exceptions:", exc)
        for f in ("M_TOV", "R_TOV", "C_TOV", "n_c_TOV_over_nsat", "log10_e_TOV", "R_1p4", "log10_Lambda_1p4", "cs2_n3"):
            v = [r["r2"][f] for r in K if f in r["r2"]]
            if v:
                print(f"  R2 of the per-EOS error with {f}: median {np.median(v):.2f} ({min(v):.2f}-{max(v):.2f})")
    print("  slope low / slope old (median):", round(float(np.median([(r["families"]["pqcd_low1"]["slope"] + r["families"]["pqcd_low2"]["slope"]) / (r["families"]["pqcd_v1"]["slope"] + r["families"]["pqcd_v2"]["slope"]) for r in K])), 2))
print("\nfit for the window 2.0-2.3 only against the common fit, test EOSs in the window: robust (bias) %")
for r in T:
    if len(r["inputs"]) == 2:
        w, c = r["window"]["2-2.3"], G[(r["dep"], tuple(r["inputs"]))]["2-2.3"]["new best"]
        print(f"  {nm(r):18s} window {100*w['robust']:.2f} ({100*w['bias']:+.2f})   common {100*c['robust']:.2f} ({100*c['bias']:+.2f})")
