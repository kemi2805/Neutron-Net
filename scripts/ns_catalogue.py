"""Merge the literature tables into one catalogue of measured neutron stars, one row per star and analysis.

    python scripts/ns_catalogue.py "research_notes/Measured neutron stars and QUR use" docs/measured_neutron_stars.csv

Adds `star` (normalised name, so that the tables can be joined), `kind` (neutron star / candidate / not a single star) and
`table` (the measurement method). Prints the number of stars per quantity and the stars whose masses in different tables disagree by more than their errors.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

TABLES = {"radio_timing_masses": "radio timing", "dynamical_masses": "optical/X-ray dynamics", "pulse_profile": "pulse profile",
          "xray_spectroscopy_radii": "X-ray spectroscopy", "gravitational_waves": "gravitational waves",
          "spins_inertia_quadrupole": "spin, I, Q, M_b"}

ALIAS = {"Vela pulsar": "B0833-45", "Crab pulsar": "B0531+21", "J0534+2200": "B0531+21",         # one star under two names
         "J1807-2500B": "J1807-2459B", "J1911-5958A": "J1910-5959A"}
# a candidate: the paper does not establish that the object is a neutron star, or that the event is real
UNSURE = re.compile(r"candidate|uncertain|not proven|probable|possible|marginal|sub-threshold|alert|\bBH\b|black hole", re.I)
NOT_ONE = re.compile(r"^(M_TOV|m_max|S25\d+|GW\d+(_\d+)?$)")               # limits, populations, whole merger events


def kind(s, rows):
    """Of one star from all its rows."""
    if NOT_ONE.match(s):
        return "not a single star"
    return "candidate" if s == "GW190814 secondary" or all(UNSURE.search(r["class"]) for r in rows) else "neutron star"


def star(name):
    n = re.sub(r"\s*\((?!.*companion).*?\)", "", name).replace("PSR ", "").replace("−", "-").strip()
    m = re.match(r"(?:(4U|SAX|XTE|EXO|IGR|KS|GRO|SRGA|2S|1E|RX|HESS|MXB|GX|GS|AX|Swift|MAXI|CXOU|3FGL|4FGL|1FGL|1RXS) ?)?([JB]?\d{3,6}(?:\.\d+)?[+-]\d{2,7}(?:\.\d+)?[A-Za-z]{0,2})(.*)", n)
    if not m:
        n = re.sub(r" secondary if .*", " secondary", n)
        return ALIAS.get(n, n)
    cat, pos, rest = m.groups()
    if cat == "4U":
        pos = re.sub(r"([+-]\d\d)\d$", r"\1", pos)            # 4U 1636-536 = 4U 1636-53
    n = " ".join(x for x in (cat, pos, rest.strip()) if x)
    return ALIAS.get(n, n)


def main(notes, out):
    rows = []
    for t, label in TABLES.items():
        with open(Path(notes) / f"{t}.csv", newline="") as f:
            rows += [{"star": star(r["name"]), "table": label, **r} for r in csv.DictReader(f)]
    by = defaultdict(list)
    for r in rows:
        by[r["star"]].append(r)
    rows = [{"star": r["star"], "kind": kind(r["star"], by[r["star"]]), **{k: v for k, v in r.items() if k != "star"}} for r in rows]
    rows.sort(key=lambda r: (r["star"].lstrip("PSRJB "), r["star"], r["table"], r["year"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["star"]].append(r)
    print({k: sum(v[0]["kind"] == k for v in by.values()) for k in ("neutron star", "candidate", "not a single star")})
    by = {k: v for k, v in by.items() if v[0]["kind"] == "neutron star"}
    err = lambda r, q: r[f"{q}_minus"] and r[f"{q}_plus"]
    n = lambda f: sum(any(f(r) for r in v) for v in by.values())
    print(f"{len(rows)} rows. Neutron stars only: {len(by)}; mass with error {n(lambda r: r['M_Msun'] and err(r, 'M'))}, radius with error "
          f"{n(lambda r: r['R_km'] and err(r, 'R'))}, spin {n(lambda r: r['spin_Hz'])}, mass and radius with error and spin "
          f"{n(lambda r: r['M_Msun'] and err(r, 'M') and r['R_km'] and err(r, 'R') and r['spin_Hz'])}")
    for t in TABLES.values():
        s = {k for k, v in by.items() if any(r["table"] == t for r in v)}
        print(f"  {t}: {sum(r['table'] == t for r in rows)} rows, {len(s)} stars")
    print("masses that differ between tables by more than 1.5 combined errors:")
    num = lambda x: float(re.sub(r"[^\d.]", "", x))
    for k, v in by.items():
        m = [(num(r["M_Msun"]), num(r["M_minus"]), num(r["M_plus"]), r["table"], r["reference"][:28]) for r in v if r["M_Msun"] and err(r, "M")]
        for i, a in enumerate(m):
            for b in m[i + 1:]:
                lo, hi = sorted((a, b))
                if a[3] != b[3] and hi[0] - lo[0] > 1.5 * (lo[2] ** 2 + hi[1] ** 2) ** 0.5:
                    print(f"  {k}: {lo[0]} ({lo[3]}, {lo[4]}) / {hi[0]} ({hi[3]}, {hi[4]})")


if __name__ == "__main__":
    main(*sys.argv[1:])
