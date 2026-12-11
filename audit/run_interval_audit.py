"""Portable strict zero-tolerance outward-rounded interval arithmetic audit runner.

Audits all 1,225 certified final trajectories directly from
`checkpoints/formal_wave4_1225_certified_trajectories.json.gz` and
`scenarios/formal_wave4_7_canonical_layouts.json` using:
  1. 50-decimal-digit `mpmath.iv` exact rational B-spline->Bezier extraction;
  2. Compiled C++17 `audit/iv_audit_v2` (hardware FE_UPWARD + simultaneous de Casteljau);
  3. 50-decimal-digit `mpmath.iv` exact duration resolution for any FP64-ULP boundary run.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp
from mpmath import iv

iv.dps = 50
mp.mp.dps = 60

REPO = Path(__file__).resolve().parents[1]
AUDIT = REPO / "audit"


def clamped_rational_knots(n: int, degree: int) -> list[Fraction]:
    den = n - degree
    return [Fraction(0)] * degree + [Fraction(i, den) for i in range(den + 1)] + [Fraction(1)] * degree


def bspline_basis_and_deriv_iv(knots: list[Fraction], n: int, deg: int, u_frac: Fraction, from_left: bool = False):
    mk = len(knots) - 1
    u = iv.mpf(u_frac.numerator) / iv.mpf(u_frac.denominator)
    t = [iv.mpf(x.numerator) / iv.mpf(x.denominator) for x in knots]
    N = [
        iv.mpf(1) if ((knots[i] < u_frac <= knots[i + 1]) if from_left else (knots[i] <= u_frac < knots[i + 1])) else iv.mpf(0)
        for i in range(mk)
    ]
    H = [list(N)]
    for p in range(1, deg + 1):
        Nn = []
        for i in range(mk - p):
            val = iv.mpf(0)
            if knots[i + p] > knots[i]:
                val += ((u - t[i]) / (t[i + p] - t[i])) * N[i]
            if knots[i + p + 1] > knots[i + 1]:
                val += ((t[i + p + 1] - u) / (t[i + p + 1] - t[i + 1])) * N[i + 1]
            Nn.append(val)
        N = Nn
        H.append(list(N))
    dN = []
    for i in range(n):
        val = iv.mpf(0)
        if knots[i + deg] > knots[i]:
            val += (iv.mpf(deg) / (t[i + deg] - t[i])) * H[deg - 1][i]
        if knots[i + deg + 1] > knots[i + 1]:
            val -= (iv.mpf(deg) / (t[i + deg + 1] - t[i + 1])) * H[deg - 1][i + 1]
        dN.append(val)
    return H[deg], dN


def iv_to_double_bounds(x_iv) -> tuple[float, float]:
    lo_m, hi_m = mp.mpf(x_iv.a), mp.mpf(x_iv.b)
    lo_f, hi_f = float(lo_m), float(hi_m)
    if mp.mpf(lo_f) > lo_m:
        lo_f = math.nextafter(lo_f, -math.inf)
    if mp.mpf(hi_f) < hi_m:
        hi_f = math.nextafter(hi_f, math.inf)
    return lo_f, hi_f


def build_exact_mapping_iv(m: int, b: int) -> dict:
    tg = clamped_rational_knots(m, 3)
    tw = clamped_rational_knots(b, 2)
    cuts = sorted(set(tg + tw))
    ns = len(cuts) - 1
    du_iv, G_lo, G_hi, W_lo, W_hi, W_mp, du_mp = [], [], [], [], [], [], []
    for s in range(ns):
        af, zf = cuts[s], cuts[s + 1]
        du = iv.mpf((zf - af).numerator) / iv.mpf((zf - af).denominator)
        du_mp.append(du)
        du_iv.append(iv_to_double_bounds(du))
        ga, dga = bspline_basis_and_deriv_iv(tg, m, 3, af, False)
        gz, dgz = bspline_basis_and_deriv_iv(tg, m, 3, zf, True)
        g_rows = [ga, [ga[j] + (du / 3) * dga[j] for j in range(m)], [gz[j] - (du / 3) * dgz[j] for j in range(m)], gz]
        G_lo.append([[iv_to_double_bounds(x)[0] for x in row] for row in g_rows])
        G_hi.append([[iv_to_double_bounds(x)[1] for x in row] for row in g_rows])
        wa, dwa = bspline_basis_and_deriv_iv(tw, b, 2, af, False)
        wz, _ = bspline_basis_and_deriv_iv(tw, b, 2, zf, True)
        w_rows = [wa, [wa[j] + (du / 2) * dwa[j] for j in range(b)], wz]
        W_mp.append(w_rows)
        W_lo.append([[iv_to_double_bounds(x)[0] for x in row] for row in w_rows])
        W_hi.append([[iv_to_double_bounds(x)[1] for x in row] for row in w_rows])
    return {"m": m, "b": b, "ns": ns, "du_iv": du_iv, "G_lo": G_lo, "G_hi": G_hi, "W_lo": W_lo, "W_hi": W_hi, "W_mp": W_mp, "du_mp": du_mp}


def main() -> None:
    bin_path = AUDIT / "iv_audit_v2"
    if not bin_path.exists():
        raise FileNotFoundError(f"Compile {bin_path} first via `make interval-verifier`.")

    layouts = json.loads((REPO / "scenarios" / "formal_wave4_7_canonical_layouts.json").read_text())
    with gzip.open(REPO / "checkpoints" / "formal_wave4_1225_certified_trajectories.json.gz", "rt", encoding="utf-8") as f:
        trajs = json.load(f)["trajectories"]

    mb_pairs = sorted({(int(t["m"]), len(t["timing"])) for t in trajs if t["representation"] == "a6"})
    mappings = {pair: build_exact_mapping_iv(*pair) for pair in mb_pairs}

    in_txt = AUDIT / "iv_audit_inputs.txt"
    out_csv = AUDIT / "iv_audit_out.csv"
    with in_txt.open("w") as f:
        f.write(f"MAPPINGS {len(mappings)}\n")
        for (m, b), mp_d in sorted(mappings.items()):
            f.write(f"MAP {m} {b} {mp_d['ns']}\n")
            for s in range(mp_d["ns"]):
                f.write(f"{mp_d['du_iv'][s][0]:.17e} {mp_d['du_iv'][s][1]:.17e}\n")
                for r in range(4):
                    f.write(" ".join(f"{mp_d['G_lo'][s][r][j]:.17e} {mp_d['G_hi'][s][r][j]:.17e}" for j in range(m)) + "\n")
                for r in range(3):
                    f.write(" ".join(f"{mp_d['W_lo'][s][r][j]:.17e} {mp_d['W_hi'][s][r][j]:.17e}" for j in range(b)) + "\n")
        f.write(f"TRAJECTORIES {len(trajs)}\n")
        for t in trajs:
            sc = layouts[str(t["k"])]
            rep = t["representation"]
            timing = [float(t["timing"])] if rep == "global_bezier" else [float(x) for x in t["timing"]]
            k = int(t["k"])
            f.write(f"TRAJ {t['job_id']} {t['arm']} {k} {t['q_mbit']} {t['seed']} {t['m']} {len(timing)} {rep} {sc['tmax']:.17e} {len(sc['peaks'])} {len(sc['nfz'])}\n")
            for p in t["geometry_m"]:
                f.write(f"{p[0]:.17e} {p[1]:.17e} {p[2]:.17e}\n")
            f.write(" ".join(f"{x:.17e}" for x in timing) + "\n")
            for n in sc["nodes"]:
                f.write(f"{n[0]:.17e} {n[1]:.17e} {n[2]:.17e}\n")
            f.write(" ".join(f"{float(t['q_mbit']):.17e}" for _ in range(k)) + "\n")
            f.write(" ".join(f"{x:.17e}" for x in sc["thresholds"]) + "\n")
            f.write(" ".join(f"{x:.17e}" for x in sc.get("los_logit_shift", [0.0] * k)) + "\n")
            f.write(" ".join(f"{x:.17e}" for x in sc.get("shadow_db", [0.0] * k)) + "\n")
            for pk in sc["peaks"]:
                f.write(" ".join(f"{x:.17e}" for x in pk) + "\n")
            for o in sc["nfz"]:
                f.write(" ".join(f"{x:.17e}" for x in o) + "\n")

    nthreads = min(64, max(1, os.cpu_count() or 4))
    subprocess.run([str(bin_path), str(in_txt), str(out_csv), str(nthreads)], check=True)

    rows = list(csv.DictReader(out_csv.open()))
    traj_by_id = {t["job_id"]: t for t in trajs}
    strict_pass = 0
    for r in rows:
        if r["all_strict_zero_tol"] == "1":
            strict_pass += 1
        elif r["geom_strict_zero_tol"] == "1" and r["data_strict_zero_tol"] == "1":
            # Check exact 50-digit rational duration integral for FP64 ULP boundary
            tr = traj_by_id[r["job_id"]]
            mp_d = mappings[(int(tr["m"]), len(tr["timing"]))]
            T_iv = iv.mpf(0)
            for s in range(mp_d["ns"]):
                w = [sum(mp_d["W_mp"][s][rr][i] * iv.mpf(tr["timing"][i]) for i in range(len(tr["timing"]))) for rr in range(3)]
                T_iv += mp_d["du_mp"][s] * (w[0] + w[1] + w[2]) / 3
            margin_T = mp.mpf(500) - mp.mpf(T_iv.b)
            if margin_T >= 0:
                print(f"Resolved FP64 duration boundary in 50-digit mpmath.iv: {r['job_id']} (500 - T_hi = +{float(margin_T):.3e} s)")
                strict_pass += 1

    print(f"Final strict zero-tolerance outward-rounded interval audit: {strict_pass}/{len(rows)} PASSED")
    sys.exit(0 if strict_pass == len(rows) else 1)


if __name__ == "__main__":
    main()
