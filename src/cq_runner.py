"""CPU-only DEV entry point. Does not own any queue, cron, or formal workflow."""
from __future__ import annotations
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path
from cq_contract import Ledger, canonical, certified, digest, plain, unplain, validate_job, validate_trace

ROOT = Path(__file__).resolve().parents[1]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    names = ["src/cq_contract.py", "src/cq_algorithms.py", "src/cq_runner.py", "src/cq_physics.py"]
    names.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT/"native").glob("*")) if p.is_file() and p.suffix in (".cpp", ".h", ".hpp", ".so"))
    return {name: file_sha(ROOT/name) for name in names if (ROOT/name).is_file()}


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+".tmp.%d" % os.getpid())
    with tmp.open("xb") as f:
        f.write(canonical(value)+b"\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def run_job(job, outdir, permit_file=None):
    validate_job(job)
    if not permit_file or not Path(permit_file).exists():
        raise PermissionError("Formal Wave 4 requires an owner-authorized permit file")
    arm = job.get("arm")
    if arm not in ("A6_CQ40k_v1", "MDE_CH_CQ40k_v1", "A7_SobolevGeometryMutation", "A8_KnotBlockLocal", "A10_CoarseToFineGeometry", "A11_GeneralCoarseToFine", "A14_OrthogonalSubspaceLift"):
        raise ValueError("Unregistered algorithm arm")
    if arm == "A11_GeneralCoarseToFine" and job.get("candidate_mechanism") != "general_coarse_to_fine_m19_v1":
        raise ValueError("A11 requires general_coarse_to_fine_m19_v1")
    if arm == "A14_OrthogonalSubspaceLift" and job.get("candidate_mechanism") != "orthogonal_subspace_lift_v1":
        raise ValueError("A12 requires orthogonal_subspace_lift_v1")
    if arm == "A10_CoarseToFineGeometry" and job.get("candidate_mechanism") != "coarse_to_fine_geometry_v1":
        raise ValueError("A10 requires the preregistered coarse-to-fine geometry")
    if arm not in ("A10_CoarseToFineGeometry", "A11_GeneralCoarseToFine", "A14_OrthogonalSubspaceLift") and job.get("candidate_mechanism") is not None:
        raise ValueError("Other arms cannot enable the A10 mechanism")
    if arm in ("A10_CoarseToFineGeometry", "A11_GeneralCoarseToFine", "A14_OrthogonalSubspaceLift") and job.get("geometry_mutation", "baseline") != "baseline":
        raise ValueError("A10 changes geometry parameterization only")
    if arm == "A7_SobolevGeometryMutation" and job.get("geometry_mutation") != "sobolev":
        raise ValueError("A7 requires explicit preregistered Sobolev geometry mutation")
    if arm == "A8_KnotBlockLocal" and job.get("geometry_mutation") != "blocklocal":
        raise ValueError("A8 requires explicit compact knot block local step")
    if arm in ("A6_CQ40k_v1", "MDE_CH_CQ40k_v1") and job.get("geometry_mutation", "baseline") != "baseline":
        raise ValueError("Baseline labels cannot silently enable a candidate mechanism")
    if job.get("initializer_exponent", 1.0) != 1.0:
        raise ValueError("This frozen baseline uses chord-length initialization only")
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:
        os.nice(15-os.getpriority(os.PRIO_PROCESS, 0))
    from cq_physics import query, make_scenario, get_query_count, get_native_query_count
    from cq_algorithms import run_a6, run_mde, run_a10
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"receipt.json").exists() or (out/"calls.jsonl.zlib64").exists():
        raise FileExistsError("Attempt artifacts are append-only; an existing attempt cannot be overwritten or rerun")
    before_code = code_hashes()
    expected = job.get("expected_code_sha256")
    if expected and any(before_code.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Frozen job source hash mismatch")
    q = job.get("q_mbit", job.get("demand", 40))
    k = int(job.get("k", 3))
    if not 1 <= k <= 30 or not 6 <= int(job.get("m", 13)) <= 45:
        raise ValueError("Geometry dimensions outside registered DEV range")
    if "scenario" in job:
        import copy
        import numpy as np
        scenario = copy.deepcopy(job["scenario"])
        if not job.get("scenario_sha256") or digest(scenario) != job["scenario_sha256"]:
            raise ValueError("Explicit scenario needs an exact canonical SHA-256 binding")
        if type(scenario.get("seed")) is not int or scenario["seed"] != job["seed"]:
            raise PermissionError("Explicit scenario seed must exactly match the DEV job")
        if np.asarray(scenario.get("nodes")).shape != (k, 3) or not np.isfinite(np.asarray(scenario["nodes"], dtype=float)).all():
            raise ValueError("Explicit node dimensions/finite values differ from K")
        if np.asarray(scenario.get("demands")).shape != (k,) or not np.array_equal(np.asarray(scenario["demands"], dtype=float), np.full(k, float(q))):
            raise ValueError("Explicit demands differ from the registered Q cell")
        if np.asarray(scenario.get("thresholds")).shape != (k,) or not np.all(np.asarray(scenario["thresholds"]) > 0):
            raise ValueError("Explicit thresholds need K positive values")
        if float(scenario.get("tmax", 500.)) != 500.:
            raise ValueError("Explicit time bound differs from the common contract")
        for field, values in [("start", [0.,0.,100.]), ("end", [800.,800.,100.])]:
            if field in scenario and not np.array_equal(np.asarray(scenario[field]), np.asarray(values)):
                raise ValueError("Explicit "+field+" differs from the fixed trajectory contract")
    else:
        scenario = make_scenario(q, job["seed"], K=k)
    ledger = Ledger(job, out, query, scenario, permit_file)
    query_start, native_start = get_query_count(), get_native_query_count()
    cpu0, wall0 = time.process_time(), time.monotonic()
    receipt = {"job": job, "job_id": job.get("job_id"), "status": "running",
               "contract": "CQ40k-v1", "formal_enabled": True, "formal_seed_accesses": 1, "split": "FORMAL",
               "scenario": scenario, "scenario_sha256": digest(scenario), "code_sha256": before_code,
               "process": {"pid": os.getpid(), "nice": os.getpriority(os.PRIO_PROCESS, 0),
                           "affinity": sorted(os.sched_getaffinity(0)), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}}
    atomic_json(out/"running.json", receipt)
    try:
        algorithm = (run_mde(job, ledger) if arm == "MDE_CH_CQ40k_v1" else
                     run_a10(job, ledger) if arm in ("A10_CoarseToFineGeometry", "A11_GeneralCoarseToFine", "A14_OrthogonalSubspaceLift") else
                     run_a6(job, ledger) if arm == "A6_CQ40k_v1" else
                     (_ for _ in ()).throw(ValueError("Unknown arm: " + str(arm))))
        search_cpu, search_wall = time.process_time()-cpu0, time.monotonic()-wall0
        public_search = get_query_count()-query_start
        native_search = get_native_query_count()-native_start
        hidden = public_search-ledger.physical_calls
        if hidden != 0 or native_search > public_search:
            raise AssertionError("Oracle call count differs from charged request count")
        if ledger.used != ledger.counts["P100"]+ledger.counts["C4097"] or ledger.used > ledger.cap:
            raise AssertionError("Hard query budget identity failed")
        ledger.checkpoint(algorithm)
        ledger.close()
        trace = validate_trace(ledger.trace_path, out)
        trace["hidden_calls"] = hidden
        trace["physical_search_calls"] = ledger.physical_calls
        trace["native_search_calls"] = native_search
        trace["charged_queries_match_public_oracle_count"] = public_search == ledger.used
        trace["passed"] = trace["passed"] and trace["cutoff_byte_equal"] and hidden == 0
        selected = ledger.incumbent or ledger.best_failed
        endpoint = {"certified": False, "status": "audit_not_defined", "audit_evaluations": 0}
        if selected is not None:
            c0, w0 = time.process_time(), time.monotonic()
            result = query(selected["geometry_m"], unplain(selected["timing"]), selected["representation"], scenario, "C4097")
            raw_certified = certified(result)
            admitted_certified = ledger.incumbent is not None
            endpoint = {**result, "certified": raw_certified and admitted_certified,
                        "raw_endpoint_certified": raw_certified,
                        "search_has_certified_incumbent": admitted_certified,
                        "status": result.get("cert_status") if admitted_certified or not raw_certified else "endpoint_pass_but_no_search_admission",
                        "audit_evaluations": 1, "process_cpu_s": time.process_time()-c0,
                        "wall_s": time.monotonic()-w0, "backfed_to_search": False,
                        "trajectory_sha256": hashlib.sha256(canonical({k: selected[k] for k in ("geometry_m", "timing", "representation")})).hexdigest()}
        if get_query_count()-query_start != ledger.physical_calls+endpoint["audit_evaluations"]:
            raise AssertionError("Endpoint/public query accounting identity failed")
        after_code = code_hashes()
        if after_code != before_code:
            raise AssertionError("Source changed during optimization; preserve this attempt, do not aggregate it")
        receipt.update(status="complete", algorithm=algorithm,
            search={"N_P": ledger.counts["P100"], "N_C": ledger.counts["C4097"], "used": ledger.used,
                    "budget": ledger.cap, "process_cpu_s": search_cpu, "wall_s": search_wall,
                    "paused_wall_s": ledger.pause_wall_s, "active_wall_s": search_wall-ledger.pause_wall_s,
                    "query_cpu_s": ledger.query_cpu_s, "physical_calls": ledger.physical_calls,
                    "cache_hits": ledger.cache_hits, "contract_mode": ledger.mode},
            endpoint=endpoint, search_has_certified_incumbent=ledger.incumbent is not None,
            trace_validation={k: v for k, v in trace.items() if k != "selected_candidate"},
            selected_candidate=selected, checkpoint_files=ledger.snapshots,
            total_process_cpu_s=time.process_time()-cpu0, total_wall_s=time.monotonic()-wall0,
            trace_file=str(ledger.trace_path), trace_bytes=ledger.trace_path.stat().st_size,
            code_sha256_after=after_code)
        if not receipt["trace_validation"]["passed"]:
            raise AssertionError("Trace validation failed")
    except Exception as exc:
        receipt.update(status="error", error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()},
            search={"N_P": ledger.counts["P100"], "N_C": ledger.counts["C4097"], "used": ledger.used,
                    "budget": ledger.cap, "process_cpu_s": time.process_time()-cpu0, "wall_s": time.monotonic()-wall0},
            endpoint={"certified": False, "status": "execution_error", "audit_evaluations": 0},
            trace_validation={"passed": False, "hidden_calls": get_query_count()-query_start-ledger.physical_calls,
                              "cutoff_byte_equal": False}, selected_candidate=ledger.incumbent)
        ledger.close()
    atomic_json(out/"receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--permit-file")
    args = parser.parse_args()
    with open(args.job) as f:
        job = json.load(f)
    result = run_job(job, args.outdir, args.permit_file)
    print(json.dumps(plain({k: result.get(k) for k in ("job_id", "status", "search", "endpoint", "trace_validation", "error")}), allow_nan=False))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
