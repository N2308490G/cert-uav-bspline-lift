# Continuously Certified 3D UAV Trajectory Planning for IoT Data Collection via Multilevel B-Spline Lifting

Official code, frozen continuous-certification oracle (`CQ40k-v1`), canonical benchmark layouts ($K=3$–$30$), certified trajectory checkpoints (1,225 trajectories), strict outward-rounded interval-arithmetic verifier, and supplementary verification artifacts for the IEEE *Transactions on Mobile Computing* manuscript:

> **Continuously Certified 3D UAV Trajectory Planning for IoT Data Collection via Multilevel B-Spline Lifting**

---

## Key Results Summary

| Benchmark / Audit | Main Verified Finding |
| :--- | :--- |
| **Wave 1 Discretization Trap** ($K=3$, 30 DEV seeds, 1,251 P100-feasible runs) | 1,146 (91.6%) fail C4097 sampled evaluation; only 102 (8.2%) certify. 743/1,149 (64.7%) violate physical kinematic/terrain limits; 922/1,251 (73.7%) still fail outside P100's 1.01% $(100/99)$ quadrature bias window. |
| **Formal Evaluation vs. MDE-CH** (6 settings, 50 unseen seeds, CQ40k-v1) | A14 certifies **300/300** vs. **179/300** (MDE-CH), wins **179/179** doubly certified pairs, saves **40.8%–67.2%** energy, and uses **25.6%–43.6%** less total CPU time. |
| **Formal Evaluation vs. Single-Level A6** (9 settings, 50 unseen seeds, CQ40k-v1) | A14 certifies **450/450** vs. **446/450** (A6), wins **346/346** pairs across all 7 $Q=40$~Mbit ($K=6$–30) and $(15,80)$ settings with **11.6%–36.3%** energy savings (Holm $p \le 8.53\times 10^{-14}$), and shows no statistically significant difference at $(8,80)$ and $(8,200)$. |
| **Outward-Rounded Interval Audit** (all 1,225 certified formal trajectories) | **1,225/1,225 (100.0%)** verified strictly feasible at zero tolerance ($\varepsilon_{\rm tol}=0$) via C++17 `FE_UPWARD` + 50-digit `mpmath.iv`. |
| **MDE-CH Decision-Log & Unified-Scale Audits** (300 traces + 202 confirmation runs) | 0 mixed-scale comparisons in all 121 uncertified runs; 0.035% flips across 7,040,421 decisions; 0 NFZs across all 1,350 formal runs; unified-scale MDE-CH shows no significant energy shift ($p \in [0.270, 0.812]$) and A14 still wins **169/169** pairs (40.69%–65.72% savings). |

---

## Repository Structure

```text
.
├── src/                        # Frozen CQ40k-v1 planners & hash-chained ledger (SHA-256 verified)
│   ├── cq_algorithms.py        # A14 (multilevel orthogonal-subspace lift), A6, A10, MDE-CH, clock solver
│   ├── cq_contract.py          # Audited 40,000-query ledger, checkpointing, trace validator
│   ├── cq_physics.py           # Representation-neutral Python wrapper for native C4097/P100 oracle
│   └── cq_runner.py            # Preregistered single-run executor with code/scenario SHA-256 checks
├── native/                     # Frozen C++17 continuous-certification physics core
│   ├── frozen_base.cpp         # Terrain, expected-gain LoS/NLoS channel, propulsion, Bernstein ops
│   └── cq_core.cpp             # P100 screening, C4097 dense eval, hull enclosures, data lower bounds
├── scenarios/
│   └── formal_wave4_7_canonical_layouts.json  # Exact FP64 coordinates for K in {3,6,8,10,15,20,30}
├── checkpoints/
│   ├── formal_wave4_1225_certified_trajectories.json.gz  # All 1,225 certified final control points & clocks
│   └── representative_milestones/                        # Full 5k/10k/20k/40k search checkpoints (9 runs)
├── audit/
│   ├── iv_audit_v2.cpp         # Strict zero-tolerance C++17 FE_UPWARD outward-rounded interval verifier
│   └── run_interval_audit.py   # End-to-end 1,225-trajectory interval audit runner (with 50-digit mpmath.iv)
├── results/
│   ├── formal_wave4/           # Per-seed energies, full 1,350-run CPU breakdown, summary JSON, PREREG.json
│   ├── dev_wave1/              # Wave 1 summary, paired tests, and 1,149-run physical failure breakdown
│   ├── dev_ablation/           # DEV switch-statistics and A10 mechanism ablation summaries
│   └── audits/                 # Outward-rounded interval audit, MDE-CH trace & unified-rank audit outputs
├── scripts/
│   ├── verify_results.py       # Zero-dependency consistency & frozen-code SHA-256 verifier
│   ├── verify_checkpoints.py   # Re-evaluates archived certified checkpoints on compiled C4097 oracle
│   └── run_single_demo.py      # Runs any (arm, K, Q, seed) from scratch under CQ40k-v1
├── docs/
│   └── supplementary.pdf       # 6-page IEEEtran Supplementary Material (Sections S-I to S-IV)
├── Makefile
├── requirements.txt
└── LICENSE
```

> **Full 1,350-Run Milestone Checkpoint Archive (Release Asset):** All 5,400 intermediate search checkpoints (`checkpoint_{05000,10000,20000,40000}.json`) and 1,350 scrubbed `receipt.json` files (~103 MB compressed) are published in [Release `v1.0.0`](https://github.com/N2308490G/cert-uav-bspline-lift/releases/tag/v1.0.0) (`formal_wave4_all_1350_checkpoints.tar.gz` + `SHA256SUMS.txt`).

---

## Requirements & Quickstart

- **OS / Compilers:** Linux (x86-64, tested with GCC 11+/12+) or macOS (Clang/GCC with C++17).
- **Python:** Python 3.10+ (`numpy`, `scipy`, `mpmath`, `matplotlib`).

### 1. Install dependencies & compile native C++17 cores
```bash
pip install -r requirements.txt
make all
```
This builds:
- `native/libcq_physics.so` (the frozen C4097/P100 continuous-certification oracle)
- `audit/iv_audit_v2` (the strict `FE_UPWARD` outward-rounded interval verifier, compiled with `-frounding-math -fno-fast-math -ffp-contract=off`)

### 2. Verify archived results & certified trajectory checkpoints (~15 seconds)
```bash
make verify
```
Runs:
1. `scripts/verify_results.py`: verifies frozen source SHA-256 digests against `PREREG.json` and checks all formal, Wave 1, interval-audit, and MDE-CH audit statistics.
2. `scripts/verify_checkpoints.py --sample 30`: loads 30 stratified certified trajectories spanning every `(arm, K, Q)` cell from `checkpoints/formal_wave4_1225_certified_trajectories.json.gz` and independently re-certifies them through `native/libcq_physics.so`.

### 3. Full audit reproduction (all 1,225 checkpoints + strict outward-rounded interval audit, ~30 seconds)
```bash
make verify-all
```
Re-certifies all 1,225 archived trajectories in C4097 and runs `audit/run_interval_audit.py` to independently confirm **1,225/1,225** strict zero-tolerance ($\varepsilon_{\rm tol}=0$) continuous feasibility under outward-rounded interval arithmetic.

### 4. Run a single planner from scratch
```bash
# Quick smoke test (2,000 queries, ~10 s)
python3 -B scripts/run_single_demo.py --arm A14 --k 3 --q 40 --seed 5037 --budget 2000

# Full formal 40,000-query run (reproduces formal seed s5037 at K=3, Q=40 Mbit)
python3 -B scripts/run_single_demo.py --arm A14 --k 3 --q 40 --seed 5037 --budget 40000
```

---

## Checkpoint Schema

Each record in `checkpoints/formal_wave4_1225_certified_trajectories.json.gz` stores the complete physical trajectory and its C4097 endpoint certificate:
- `geometry_m`: $M \times 3$ control points $\mathbf{P} \in \mathbb{R}^{M \times 3}$ (meters) with fixed endpoints $(0,0,100)$ and $(800,800,100)$.
- `timing`: positive quadratic B-spline clock vector $c \in \mathbb{R}_{>0}^{N_\tau}$ (for `representation == "a6"`, covering A14 and A6) or scalar duration $T > 0$ (for `representation == "global_bezier"`, MDE-CH).
- `energy_j`, `flight_j`, `comm_j`, `duration_s`, `min_clearance_m`, `max_speed_m_s`, `max_axis_acc_m_s2`, `certified_lower_mbit`, `trajectory_sha256`.

Each directory under `checkpoints/representative_milestones/<job_id>/` additionally stores the exact population, RNG bit-generator state, incumbent, and hash-chain digest at queries `5,000`, `10,000`, `20,000`, and `40,000`.

---

## License & Citation

Released under the [MIT License](LICENSE). If you use this code, certified trajectories, or continuous-certification benchmark, please cite our IEEE TMC manuscript:

```bibtex
@article{certuav2026bspline,
  title   = {Continuously Certified 3D UAV Trajectory Planning for IoT Data Collection via Multilevel B-Spline Lifting},
  author  = {Anonymous Authors},
  journal = {IEEE Transactions on Mobile Computing},
  year    = {2026},
  note    = {Under review}
}
```
