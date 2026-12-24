"""P023 = R_pc(C, Ibar, chi) in the latent, and what the latent predicted for sets of four that had no pQCD fit (PHASE7 §26).

Reads quad_search's compare.json, measured.json and latent.json per population and writes summary.{json,md}:
  P023      scatter, rank of the set and gain over its best triple, latent and measured, per decoder
  all       rank correlations and the tight end, with the definitions of §20.6
  new sets  the sets of four with R_pc that no earlier run fitted on pQCD (the engine's measurable-input run had only
            those with at most one member outside C, Ibar, Qbar, chi). Their EOS/106 fits did exist, so the latent is
            compared with a baseline: the EOS/106 fits' order used as the prediction for pQCD.

    python scripts/rpc_latent_summary.py reports/phase7/round3/rpc_latent
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

P023 = frozenset(("Rpc", "C", "Ibar", "chi"))
INPUTS = {"C", "Ibar", "Qbar", "chi"}
CUT = 1e-3          # "the tight end": measured below 0.1 % (the reports hold fractions)


def sets(rows, key):
    """Tightest dependent per set: {set: value}, over the pairs the comparison kept."""
    out = {}
    for r in rows:
        k = frozenset(r["subset"])
        out[k] = min(out.get(k, np.inf), r[key])
    return out


def tight(lat, mea, cut=CUT):
    ks = [k for k in mea if mea[k] < cut]
    return {"n": len(ks), "spearman": float(spearmanr([lat[k] for k in ks], [mea[k] for k in ks])[0]),
            "ratio": float(np.median([lat[k] / mea[k] for k in ks]))}


def overlap(lat, mea, a, b):
    """How many of the a tightest by lat are among the b tightest by mea."""
    return len(set(sorted(lat, key=lat.get)[:a]) & set(sorted(mea, key=mea.get)[:b]))


def main(root):
    root, res = Path(root), {}
    cmp_ = {p: json.loads((root / "quad_search" / p / "compare.json").read_text()) for p in ("pqcd", "eos106")}
    rows = {p: [[r for r in c["rows"] if not r["focus"]] for c in cmp_[p]] for p in cmp_}
    eos = sets(rows["eos106"][0], "measured")
    for p in rows:
        res[p] = []
        for c, rr in zip(cmp_[p], rows[p]):
            lat, mea = sets(rr, "latent"), sets(rr, "measured")
            r = next(x for x in rr if frozenset(x["subset"]) == P023 and x["dep"] == "Rpc")
            order_l, order_m = sorted(lat, key=lat.get), sorted(mea, key=mea.get)
            o = {"run": c["run"], "n_sets": len(lat),
                 "P023": {"latent": r["latent"], "measured": r["measured"], "latent_rank": order_l.index(P023) + 1,
                          "measured_rank": order_m.index(P023) + 1, "latent_gain": r["latent_gain"],
                          "measured_gain": r["measured_gain"], "frac": r["frac"]},
                 "spearman_pairs": c["spearman_all"], "spearman_sets": float(spearmanr(*zip(*[(lat[k], mea[k]) for k in lat]))[0]),
                 "tight_sets": tight(lat, mea), "top10_in_15": overlap(lat, mea, 10, 15), "top20_in_20": overlap(mea, lat, 20, 20)}
            pr = [x for x in rr if x["measured"] < CUT]
            o["tight_pairs"] = {"n": len(pr), "spearman": float(spearmanr([x["latent"] for x in pr], [x["measured"] for x in pr])[0]),
                                "ratio": float(np.median([x["latent"] / x["measured"] for x in pr]))}
            if p == "pqcd":
                new = {k for k in lat if "Rpc" in k and len(k - INPUTS) > 1 and k in eos}
                a, b, m = ({k: d[k] for k in new} for d in (lat, eos, mea))
                ks = sorted(new, key=sorted)
                o["new"] = {"n": len(new), "spearman_latent": float(spearmanr([a[k] for k in ks], [m[k] for k in ks])[0]),
                            "spearman_eos106_fits": float(spearmanr([b[k] for k in ks], [m[k] for k in ks])[0]),
                            "tight_latent": tight(a, m), "tight_eos106_fits": tight(b, m),
                            "top10_in_10_latent": overlap(a, m, 10, 10), "top10_in_10_eos106_fits": overlap(b, m, 10, 10),
                            "top": [{"set": sorted(k), "latent": a[k], "latent_rank_new": sorted(a, key=a.get).index(k) + 1,
                                     "pqcd": m[k], "eos106": b[k]} for k in sorted(m, key=m.get)[:10]]}
            res[p].append(o)
    (root / "summary.json").write_text(json.dumps(res, indent=1))
    f = lambda v: " / ".join(v)
    md = ["# P023 in the latent, and the sets without a pQCD fit", "", "Seeds 0 / 1 / 2; scatters in %.", "",
          "| | pQCD | EOS/106 |", "|---|---|---|"]
    line = lambda name, g: md.append(f"| {name} | " + " | ".join(f([g(o) for o in res[p]]) for p in ("pqcd", "eos106")) + " |")
    line("P023: latent scatter", lambda o: f"{100 * o['P023']['latent']:.4f}")
    line("P023: measured (degree 8)", lambda o: f"{100 * o['P023']['measured']:.4f}")
    line("P023: latent rank of the set", lambda o: f"{o['P023']['latent_rank']}/{o['n_sets']}")
    line("P023: measured rank", lambda o: str(o["P023"]["measured_rank"]))
    line("P023: gain over the best triple, latent", lambda o: f"{o['P023']['latent_gain']:.1f}")
    line("P023: gain, measured", lambda o: f"{o['P023']['measured_gain']:.1f}")
    line("rank correlation, all pairs", lambda o: f"{o['spearman_pairs']:.3f}")
    line("pairs measured below 0.1 %: n", lambda o: str(o["tight_pairs"]["n"]))
    line("— rank correlation", lambda o: f"{o['tight_pairs']['spearman']:.2f}")
    line("— latent / measured", lambda o: f"{o['tight_pairs']['ratio']:.2f}")
    line("sets below 0.1 %: n", lambda o: str(o["tight_sets"]["n"]))
    line("— rank correlation", lambda o: f"{o['tight_sets']['spearman']:.2f}")
    line("— latent / measured", lambda o: f"{o['tight_sets']['ratio']:.2f}")
    line("latent's 10 tightest among the 15 tightest measured", lambda o: str(o["top10_in_15"]))
    line("20 tightest measured inside the latent's 20", lambda o: str(o["top20_in_20"]))
    n = [o["new"] for o in res["pqcd"]]
    e = n[0]["tight_eos106_fits"]
    col = lambda fmt, g: f([format(g(x), fmt) for x in n])
    md += ["", f"## Sets with R_pc and no earlier pQCD fit ({n[0]['n']})", "",
           "| predictor of the pQCD fits | rank correlation | below 0.1 %% (n = %d) | 10 tightest in common |" % e["n"], "|---|---|---|---|",
           "| latent, seeds 0 / 1 / 2 | " + col(".3f", lambda x: x["spearman_latent"]) + " | "
           + col(".2f", lambda x: x["tight_latent"]["spearman"]) + " | " + col("d", lambda x: x["top10_in_10_latent"]) + " |",
           "| the EOS/106 fits (known before) | %.3f | %.2f | %d |" % (n[0]["spearman_eos106_fits"], e["spearman"], n[0]["top10_in_10_eos106_fits"]),
           "", "| set | pQCD fit | EOS/106 fit | latent, seeds 0 / 1 / 2 (rank among these sets) |", "|---|---|---|---|"]
    for i, t in enumerate(n[0]["top"]):
        ls = [next((y for y in x["top"] if y["set"] == t["set"]), None) for x in n]
        md.append(f"| {', '.join(t['set'])} | {100 * t['pqcd']:.4f} | {100 * t['eos106']:.4f} | " +
                  f([f"{100 * y['latent']:.3f} ({y['latent_rank_new']})" if y else "–" for y in ls]) + " |")
    (root / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
