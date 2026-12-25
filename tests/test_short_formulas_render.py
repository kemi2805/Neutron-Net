import json
from pathlib import Path

import src.discovery.short_formulas as S

R = Path(__file__).resolve().parents[1] / "reports/phase7/round3"
OLD = R / "formulas/meas_rpc_v2"


def _cat(p):
    d = json.loads((p / "short_formulas.json").read_text())
    return d["formulas"], d["meta"]


def test_plain_catalogue_unchanged_and_mtov_columns_match_the_group_errors():
    """Without groups the old catalogue renders as published; with them every pQCD row carries its own errors by M_TOV,
    and each relation of the old catalogue is either in the new table or in the block for M_TOV >= 2.2 Msun."""
    old, meta = _cat(OLD)
    note = (OLD / "QURS.md").read_text().split("\n")[2]
    assert S.render(old, meta, "QURs with measurable inputs, per EOS family", note) == (OLD / "QURS.md").read_text()

    new, meta = _cat(R / "formulas/meas_mtov20_v2")
    groups = json.loads((R / "mtov20/groups/mtov_groups.json").read_text())["relations"]
    text = S.render(new, meta, groups=groups, old=old)
    key = lambda f: (f["dep"], tuple(sorted(f["inputs"])))                       # noqa: E731
    G = {key(r): r["groups"] for r in groups}
    rows = [l.split(" | ") for l in text.split("\n") if l.startswith("| P")]
    merged = [f for f in S.merge_equivalent(new) if f["family"] == "pqcd"]
    assert len(rows) == len(merged)
    for f in merged:
        x = G[key(f)]["2-2.3"]["new formula"]
        assert any(r[1] == S.relation_text(f) and f"{100 * x['bias']:+.3f} ({100 * x['robust']:.3f})" == r[-2] for r in rows), f["inputs"]
    left = {key(f) for f in old if f and f["family"] == "pqcd"} - {key(f) for f in new if f and f["family"] == "pqcd"}
    shown = [l for l in text.split("\n") if l.startswith("| H")]
    assert left and len(shown) == len(S.merge_equivalent([f for f in old if f and f["family"] == "pqcd" and key(f) in left]))
