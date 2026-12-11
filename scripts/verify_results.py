"""Zero-dependency verification of published formal, Wave 1, and supplementary audit metrics."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ok: list[str] = []
bad: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        ok.append(name)
    else:
        bad.append(f"{name}: {detail}")


# 1. Verify frozen code SHA-256 against PREREG.json (for the 6 source files)
prereg = json.loads((REPO / "results" / "formal_wave4" / "PREREG.json").read_text())
code_hashes = prereg.get("code_sha256", {})
for rel, expected in code_hashes.items():
    if rel.endswith(".so"):
        continue  # platform-compiled binary built locally by `make physics`
    p = REPO / rel
    if p.exists():
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        check(f"frozen code SHA-256 ({rel})", actual == expected, f"{actual} != {expected}")

# 2. Verify Formal Wave 4 1,350-run dataset & CPU decomposition
fw4_rows = list(csv.DictReader((REPO / "results" / "formal_wave4" / "formal_wave4_per_seed_full_cpu.csv").open()))
check("1,350 formal runs present", len(fw4_rows) == 1350, str(len(fw4_rows)))
check("1,225 certified formal runs", sum(int(r["certified"]) for r in fw4_rows) == 1225)
check("A14 600/600 certified", sum(int(r["certified"]) for r in fw4_rows if r["arm"] == "A14_OrthogonalSubspaceLift") == 600)
check("A6 446/450 certified", sum(int(r["certified"]) for r in fw4_rows if r["arm"] == "A6_CQ40k_v1") == 446)
check("MDE-CH 179/300 certified", sum(int(r["certified"]) for r in fw4_rows if r["arm"] == "MDE_CH_CQ40k_v1") == 179)

# 3. Verify 1,225 certified checkpoints bundle
with gzip.open(REPO / "checkpoints" / "formal_wave4_1225_certified_trajectories.json.gz", "rt", encoding="utf-8") as f:
    bundle = json.load(f)
check("1,225 certified checkpoints in bundle", bundle["count"] == 1225 and len(bundle["trajectories"]) == 1225)

# 4. Verify 7 canonical layouts (zero NFZs, zero waves, 92 total nodes)
layouts = json.loads((REPO / "scenarios" / "formal_wave4_7_canonical_layouts.json").read_text())
check("7 canonical layouts K=3..30", sorted(int(k) for k in layouts) == [3, 6, 8, 10, 15, 20, 30])
check("zero NFZs and zero waves across all 7 layouts", all(len(v["nfz"]) == 0 and len(v["waves"]) == 0 for v in layouts.values()))
check("92 total ground nodes", sum(len(v["nodes"]) for v in layouts.values()) == 92)

# 5. Verify Wave 1 failure decomposition
w1 = json.loads((REPO / "results" / "dev_wave1" / "wave1_failure_breakdown.json").read_text())
check("Wave 1 1,149 uncertified of 1,251 P100-feasible", w1["search_feasible"] == 1251 and w1["failed_total"] == 1149)
check("Wave 1 922/1,251 (73.7%) fail beyond 1.01% bias", (w1["failed_total"] - w1["data_only_within_1_01pct_p100_bias"]) == 922)

# 6. Verify strict zero-tolerance outward-rounded interval audit
iv = json.loads((REPO / "results" / "audits" / "outward_rounded_interval_audit_summary.json").read_text())
check("Interval audit 1,225/1,225 strict zero-tolerance pass", iv["final_strict_zero_tol_pass"] == 1225 and iv["total_audited"] == 1225)

# 7. Verify MDE-CH 300-trace audit & 202-run unified-scale confirmation
mde = json.loads((REPO / "results" / "audits" / "mde_mixed_scale_audit.json").read_text())
check("MDE-CH 300 traces (7,040,421 decisions)", mde["all_300"]["runs"] == 300 and mde["all_300"]["total_decisions"] == 7040421)
check("MDE-CH 0 mixed decisions on all 121 uncertified runs", mde["uncertified_121"]["mixed_total"] == 0)
check("MDE-CH 2,432 flips (0.035%)", mde["all_300"]["mixed_flip_vs_unified_p100"] == 2432)

conf = json.loads((REPO / "results" / "audits" / "mde_unified_rank_confirm_summary.json").read_text())
check("Unified-scale MDE-CH confirmation 202 runs, A14 169/169 wins", conf["total_runs"] == 202 and conf["total_a14_vs_unified_wins"] == "169/169")

print(f"Results & artifact integrity verification: PASSED {len(ok)}, FAILED {len(bad)}")
for item in bad:
    print("FAIL:", item)
sys.exit(1 if bad else 0)
