"""Run a single audited CQ40k-v1 planning experiment on any canonical benchmark layout.

Example:
    python3 -B scripts/run_single_demo.py --arm A14 --k 3 --q 40 --seed 5037 --budget 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import cq_algorithms as alg  # noqa: E402
import cq_contract as ctr  # noqa: E402
import cq_physics as phys  # noqa: E402

M_BY_K = {3: 13, 6: 19, 8: 23, 10: 27, 15: 37, 20: 45, 30: 45}
ARM_META = {
    "A14": ("A14_OrthogonalSubspaceLift", "orthogonal_subspace_lift_v1", alg.run_a10),
    "A6": ("A6_CQ40k_v1", "single_level_a6_v1", alg.run_a6),
    "MDE-CH": ("MDE_CH_CQ40k_v1", "mde_ch_v1", alg.run_mde),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARM_META.keys()), default="A14")
    ap.add_argument("--k", type=int, choices=sorted(M_BY_K.keys()), default=3)
    ap.add_argument("--q", type=int, default=40)
    ap.add_argument("--seed", type=int, default=5037, help="Formal seed in 5000..5049")
    ap.add_argument("--budget", type=int, default=40000, help="Total CQ40k-v1 query budget (40000 for formal runs)")
    ap.add_argument("--outdir", type=str, default=None, help="Output directory for trace/checkpoints (temp dir if omitted)")
    args = ap.parse_args()

    layouts = json.loads((REPO / "scenarios" / "formal_wave4_7_canonical_layouts.json").read_text())
    sc = dict(layouts[str(args.k)])
    sc["seed"] = int(args.seed)
    sc["demands"] = [float(args.q)] * int(args.k)
    sc["q_mbit"] = float(args.q)

    arm_name, mech, runner_fn = ARM_META[args.arm]
    job = {
        "job_id": f"DEMO__{arm_name}__k{args.k}__q{args.q}__s{args.seed}",
        "arm": arm_name,
        "candidate_mechanism": mech,
        "geometry_mutation": "baseline",
        "k": int(args.k),
        "m": M_BY_K[args.k],
        "q_mbit": int(args.q),
        "seed": int(args.seed),
        "budget": int(args.budget),
        "contract_mode": "mixed",
        "split": "FORMAL",
        "formal_enabled": True,
        "scenario": sc,
    }

    outdir = Path(args.outdir) if args.outdir else Path(tempfile.mkdtemp(prefix="cq40k_demo_"))
    outdir.mkdir(parents=True, exist_ok=True)

    ledger = ctr.Ledger(job, outdir, phys.query, sc)
    try:
        alg_info = runner_fn(job, ledger)
    finally:
        ledger.close()

    tv = ctr.validate_trace(ledger.trace_path)
    assert tv["passed"], f"Trace validation failed: {tv}"

    sel = ledger.incumbent or ledger.best_failed
    ep = phys.query(sel["geometry_m"], sel["timing"], sel["representation"], sc, "C4097")
    certified = bool(ep["certified"]) and (ledger.incumbent is not None)
    print(
        f"Completed {job['job_id']} (budget={args.budget}, N_P={ledger.counts['P100']}, N_C={ledger.counts['C4097']})\n"
        f"  certified       : {certified}\n"
        f"  energy_kj       : {ep['energy_j']/1000.0:.3f} kJ (flight={ep['flight_j']/1000.0:.3f}, comm={ep['comm_j']/1000.0:.3f})\n"
        f"  duration_s      : {ep['duration_s']:.2f} s\n"
        f"  min_clearance_m : {ep['min_clearance_m']:.3f} m\n"
        f"  max_speed_m_s   : {ep['max_speed_m_s']:.3f} m/s\n"
        f"  max_axis_acc    : {max(ep['max_axis_acc_m_s2']):.4f} m/s^2\n"
        f"  min_cert_lower  : {min(ep['certified_lower_mbit']):.3f} Mbit\n"
        f"  outdir          : {outdir}"
    )


if __name__ == "__main__":
    main()
