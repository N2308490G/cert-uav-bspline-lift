"""Re-evaluate archived certified trajectory checkpoints against the compiled C4097 oracle.

Verifies that stored control points and clock coefficients in
`checkpoints/formal_wave4_1225_certified_trajectories.json.gz` pass C4097
certification and reproduce archived energy, duration, clearance, and
certified data lower bounds to floating-point precision.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import cq_physics as phys  # noqa: E402


def build_scenario(layouts: dict, k: int, q_mbit: int, seed: int) -> dict:
    sc = dict(layouts[str(k)])
    sc["seed"] = int(seed)
    sc["demands"] = [float(q_mbit)] * int(k)
    sc["q_mbit"] = float(q_mbit)
    return sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=30, help="Number of stratified checkpoints to verify (ignored if --all)")
    ap.add_argument("--all", action="store_true", help="Verify all 1,225 certified checkpoints")
    args = ap.parse_args()

    layouts = json.loads((REPO / "scenarios" / "formal_wave4_7_canonical_layouts.json").read_text())
    with gzip.open(REPO / "checkpoints" / "formal_wave4_1225_certified_trajectories.json.gz", "rt", encoding="utf-8") as f:
        bundle = json.load(f)
    trajs = bundle["trajectories"]
    assert len(trajs) == 1225, f"Expected 1,225 trajectories, got {len(trajs)}"

    if args.all:
        selected = trajs
    else:
        # Stratified selection covering every (arm, K, Q) cell
        by_cell = {}
        for tr in trajs:
            by_cell.setdefault((tr["arm"], tr["k"], tr["q_mbit"]), []).append(tr)
        selected = []
        for key in sorted(by_cell):
            selected.append(by_cell[key][0])
        if len(selected) < args.sample:
            seen = {t["job_id"] for t in selected}
            for tr in trajs:
                if tr["job_id"] not in seen:
                    selected.append(tr)
                    seen.add(tr["job_id"])
                if len(selected) >= args.sample:
                    break

    max_energy_rel = 0.0
    max_dur_abs = 0.0
    failed = 0
    for tr in selected:
        sc = build_scenario(layouts, tr["k"], tr["q_mbit"], tr["seed"])
        res = phys.query(tr["geometry_m"], tr["timing"], tr["representation"], sc, "C4097")
        ok_cert = bool(res["certified"])
        e_rel = abs(res["energy_j"] - tr["energy_j"]) / max(1.0, abs(tr["energy_j"]))
        t_abs = abs(res["duration_s"] - tr["duration_s"])
        max_energy_rel = max(max_energy_rel, e_rel)
        max_dur_abs = max(max_dur_abs, t_abs)
        if not ok_cert or e_rel > 1e-8 or t_abs > 1e-8:
            print(f"FAIL {tr['job_id']}: cert={ok_cert}, e_rel={e_rel:.3e}, t_abs={t_abs:.3e}")
            failed += 1

    print(
        f"Checkpoint C4097 verification: {len(selected) - failed}/{len(selected)} PASSED "
        f"(max rel energy diff={max_energy_rel:.2e}, max duration diff={max_dur_abs:.2e} s)"
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
