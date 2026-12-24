"""Select the stars with a published mass, radius and spin from the literature tables for slow_spin apply (PHASE7 §27).

One row per star and analysis, picked by hand (list PICK): independent pulse-profile results and the X-ray spectra whose
authors regard them as measurements. Values are copied from the CSV tables, not retyped; 90 % ranges are scaled to 68 %.

    python scripts/observed_stars.py "research_notes/Measured neutron stars and QUR use" OUT.csv
"""
import csv
import sys
from pathlib import Path

PICK = [  # (table, name starts with, arXiv id, M, R, label)
    ("pulse_profile", "PSR J0030", "1912.05702", "1.34", "12.71", "Riley+ 2019"),
    ("pulse_profile", "PSR J0030", "1912.05705", "1.44", "13.02", "Miller+ 2019"),
    ("pulse_profile", "PSR J0030", "2308.09469", "1.40", "11.71", "Vinciguerra+ 2024 a"),
    ("pulse_profile", "PSR J0030", "2308.09469", "1.70", "14.44", "Vinciguerra+ 2024 b"),
    ("pulse_profile", "PSR J0030", "2602.23743", "1.43", "12.68", "Kini+ 2026"),
    ("pulse_profile", "PSR J0740", "2406.14466", "2.073", "12.49", "Salmi+ 2024"),
    ("pulse_profile", "PSR J0740", "2406.14467", "2.066", "12.92", "Dittmann+ 2024"),
    ("pulse_profile", "PSR J0740", "2612.13835", "2.07", "11.59", "Huang 2026 (preprint)"),
    ("pulse_profile", "PSR J0437", "2407.06789", "1.418", "11.36", "Choudhury+ 2024"),
    ("pulse_profile", "PSR J0437", "2512.08790", "1.431", "13.892", "Miller+ 2026"),
    ("pulse_profile", "PSR J0437", "2605.05429", "1.38", "13.25", "Qi+ 2026"),
    ("pulse_profile", "PSR J0437", "2610.41846", "1.377", "11.35", "Stammler+ 2026 (preprint)"),
    ("pulse_profile", "PSR J1231", "2409.14923", "1.04", "12.60", "Salmi+ 2024b (radius prior-driven)"),
    ("pulse_profile", "PSR J1231", "2502.09147", "1.12", "9.91", "Qi+ 2025 (spherical star)"),
    ("pulse_profile", "PSR J0614", "2506.14883", "1.44", "10.29", "Mauviard+ 2025"),
    ("pulse_profile", "PSR J0614", "2609.00965", "1.436", "11.157", "Miller+ 2026 (preprint)"),
    ("pulse_profile", "PSR J1614", "2609.00172", "1.937", "10.06", "Mauviard+ 2026 (preprint)"),
    ("pulse_profile", "PSR J2124", "2607.03721", "1.8", "11.7", "Gonzalez-Caniulef+ 2026"),
    ("xray_spectroscopy_radii", "4U 1702", "1709.09120", "1.9", "12.4", "Nattila+ 2017 (non-rotating fit)"),
    ("xray_spectroscopy_radii", "SAX J1810", "2005.09759", "1.5", "11.8", "Suleimanov+ 2020 (M fixed, i = 60 deg)"),
    ("xray_spectroscopy_radii", "EXO 0748", "2606.23466", "1.77", "12.62", "Wang+ 2026 (non-rotating fit)"),
    ("xray_spectroscopy_radii", "Aql X-1", "1806.04557", "1.8", "10.2", "Marino+ 2018 (non-rotating fit)"),
]

# the table's R is that of the equivalent non-rotating star; sigma and C need the equatorial radius of the same row
R_EQ = {"2005.09759": ("12.3", "0.6", "equatorial R=12.3+-0.6 (i=60)")}


def main(notes, out):
    tab = {t: list(csv.DictReader(open(Path(notes) / f"{t}.csv", newline=""))) for t in {p[0] for p in PICK}}
    rows = []
    for t, name, ax, M, R, label in PICK:
        hit = [r for r in tab[t] if r["name"].startswith(name) and ax in r["arxiv"] and r["M_Msun"] == M and r["R_km"] == R]
        assert len(hit) == 1, (name, label, len(hit))
        r = hit[0]
        k = 1 / 1.645 if r["credible_level"].startswith("90") else 1.0
        e = {c: f"{k * float(r[c] or 0):.4g}" for c in ("M_minus", "M_plus", "R_minus", "R_plus")}
        if ax in R_EQ:
            R, e["R_minus"], text = R_EQ[ax]
            e["R_plus"] = e["R_minus"]
            assert text in r["other_quantity"]
        rows.append({"name": r["name"], "analysis": label, "M_Msun": M, "R_km": R, **e, "spin_Hz": r["spin_Hz"], "arxiv": ax})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["name", "analysis", "M_Msun", "M_minus", "M_plus", "R_km", "R_minus", "R_plus", "spin_Hz", "arxiv"])
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows,", len({r["name"] for r in rows}), "stars")


if __name__ == "__main__":
    main(*sys.argv[1:])
