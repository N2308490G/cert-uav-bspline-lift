"""CQ40k-v1: complete-query charging, immutable clocks, recoverable append-only WAL.

Only this module may invoke the supplied physics callback during search. Every
request has a durable-to-the-process reservation record before the callback.
Records are independent zlib-compressed canonical-JSON lines, not a mutable DB.
An uncompleted reservation remains charged and is never silently retried.
"""
from __future__ import annotations
import base64
import copy
import hashlib
import json
import math
import os
import time
import zlib
from pathlib import Path

CONTRACT_VERSION = "CQ40k-v1"
MILESTONES = (5000, 10000, 20000, 40000)


class BudgetExhausted(RuntimeError):
    pass


def plain(value):
    """Lossless FP64 round-trip through JSON, including explicit exceptional bits."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"__fp64__": "+inf" if value == math.inf else "-inf" if value == -math.inf else "nan"}
    return value


def unplain(value):
    if isinstance(value, dict):
        if set(value) == {"__fp64__"}:
            return {"+inf": math.inf, "-inf": -math.inf, "nan": math.nan}[value["__fp64__"]]
        return {k: unplain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unplain(v) for v in value]
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def finite(value, default=math.inf):
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (ValueError, TypeError):
        return default


def certified(result):
    return bool(result.get("feasible")) and result.get("cert_status") == "certified"


def trajectory(cp, timing, representation):
    return {"geometry_m": plain(cp), "timing": plain(timing), "representation": representation}


def validate_job(job):
    seed = job.get("seed")
    if type(seed) is not int or seed not in range(5000, 5050):
        raise PermissionError("FORMAL Wave 4 only: seed must be an integer in 5000..5049")
    if job.get("formal_enabled", False) is not True or job.get("split") != "FORMAL":
        raise PermissionError("Formal Wave 4 requires formal_enabled=True and split=FORMAL")
    if job.get("contract_mode", "mixed") not in ("mixed", "all_c"):
        raise ValueError("Only preregistered mixed-query or all-C contracts exist")
    if not 1 <= int(job.get("budget", 40000)) <= 40000:
        raise ValueError("CQ40k hard budget must be 1..40000")


class Ledger:
    def __init__(self, job, outdir, oracle, scenario, permit_file=None):
        validate_job(job)  # Before files or scenario evaluation.
        self.job = copy.deepcopy(job)
        self.scenario = copy.deepcopy(scenario)
        if int(self.scenario.get("seed", job["seed"])) != job["seed"]:
            raise PermissionError("Scenario and optimizer DEV seed mismatch")
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.oracle = oracle
        self.permit_file = Path(permit_file) if permit_file else None
        self.cap = int(job.get("budget", 40000))
        self.mode = job.get("contract_mode", "mixed")
        self.counts = {"P100": 0, "C4097": 0}
        self.used = 0
        self.physical_calls = 0
        self.cache_hits = 0  # Contract v1 deliberately uses no query cache.
        self.pending = {}
        self.p_seen = {}
        self.incumbent = None
        self.best_failed = None
        self.query_serial = 0
        self.query_cpu_s = 0.0
        self.start_cpu = time.process_time()
        self.start_wall = time.monotonic()
        self.pause_wall_s = 0.0
        self.previous_hash = "0" * 64
        self.event_index = 0
        self.snapshots = {}
        self.checkpoint_callback = None
        self.trace_path = self.outdir / "calls.jsonl.zlib64"
        self.fd = os.open(self.trace_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND, 0o600)
        self._event({"type": "header", "contract": CONTRACT_VERSION, "job": job,
                     "scenario": scenario, "physical_query_cache": False,
                     "format": "one independent zlib-compressed canonical JSON event per base64 line",
                     "budget_semantics": "mixed N_P+N_C<=cap; all_c N_C<=cap; all requests complete fixed trajectories"})

    @property
    def remaining(self):
        return self.cap - self.used

    def _event(self, body):
        record = {"event_index": self.event_index, "previous_sha256": self.previous_hash, **body}
        h = digest(record)
        packed = base64.b64encode(zlib.compress(canonical({**record, "sha256": h}), level=1)) + b"\n"
        view = memoryview(packed)
        while view:
            n = os.write(self.fd, view)
            view = view[n:]
        self.previous_hash = h
        self.event_index += 1
        return h

    def wait_for_permit(self):
        if self.permit_file is None:
            return
        began = time.monotonic()
        waited = False
        while True:
            try:
                p = json.loads(self.permit_file.read_text())
                allowed = p.get("allowed") is True and float(p.get("expires_at", 0.)) > time.time()
            except (OSError, ValueError, TypeError):
                allowed = False
            if allowed:
                break
            waited = True
            time.sleep(0.25)
        if waited:
            self.pause_wall_s += time.monotonic() - began

    def _incumbent_ref(self):
        if self.incumbent is None:
            return None
        return {"request_id": self.incumbent["request_id"], "solution_sha256": digest(self.incumbent)}

    def query(self, cp, timing, representation, mode, phase, rng_state=None):
        if mode not in ("P100", "C4097"):
            raise ValueError("Unknown query mode")
        if self.mode == "all_c" and mode != "C4097":
            raise ValueError("The equal-C sensitivity contract has no P queries")
        if self.remaining < 1:
            raise BudgetExhausted("No remaining complete-query allowance")
        self.wait_for_permit()
        limit = self.job.get("cpu_limit_s")
        if limit is not None and time.process_time() - self.start_cpu > float(limit):
            raise TimeoutError("Preregistered process CPU limit exceeded")
        inp = trajectory(cp, timing, representation)
        key = digest(inp)
        self.used += 1
        self.counts[mode] += 1
        self.query_serial += 1
        rid = self.query_serial
        before = self._incumbent_ref()
        self.pending[rid] = inp
        self._event({"type": "reserve", "request_id": rid, "used": self.used,
                     "N_P": self.counts["P100"], "N_C": self.counts["C4097"],
                     "mode": mode, "phase": phase, "input": inp, "input_sha256": key,
                     "incumbent_before": before, "rng_state": rng_state})
        c0, w0 = time.process_time(), time.monotonic()
        self.physical_calls += 1
        try:
            response = self.oracle(cp, timing, representation, self.scenario, mode)
            if not isinstance(response, dict) or "energy_j" not in response or "feasible" not in response:
                raise TypeError("Common oracle returned an incomplete response")
        except Exception as exc:
            self._event({"type": "query_error", "request_id": rid, "charged": True,
                         "exception": type(exc).__name__, "message": str(exc),
                         "cpu_s": time.process_time()-c0, "wall_s": time.monotonic()-w0})
            os.fsync(self.fd)
            raise
        elapsed_cpu = time.process_time() - c0
        self.query_cpu_s += elapsed_cpu
        if mode == "P100":
            self.p_seen[key] = rid
        eligible = mode == "C4097" and (self.mode == "all_c" or key in self.p_seen)
        winner = {"request_id": rid, **inp, "evaluation": plain(response)}
        improved = eligible and certified(response) and (self.incumbent is None or finite(response["energy_j"]) < finite(unplain(self.incumbent["evaluation"])["energy_j"]))
        if improved:
            self.incumbent = winner
        violation = finite(response.get("violation"))
        if self.best_failed is None or (violation, finite(response["energy_j"])) < (finite(unplain(self.best_failed["evaluation"]).get("violation")), finite(unplain(self.best_failed["evaluation"])["energy_j"])):
            self.best_failed = winner
        self._event({"type": "complete", "request_id": rid, "used": self.used,
                     "mode": mode, "input_sha256": key, "response": response,
                     "eligible_for_certified_archive": eligible,
                     "matching_P_request_id": self.p_seen.get(key) if mode == "C4097" else None,
                     "incumbent_before": before, "incumbent_after": self._incumbent_ref(),
                     "archive_improved": improved, "cpu_s": elapsed_cpu,
                     "wall_s": time.monotonic()-w0, "cache_hit": False})
        del self.pending[rid]
        if self.used in MILESTONES or self.used == self.cap:
            self.checkpoint()
        return {"request_id": rid, "input_sha256": key, "mode": mode,
                "cp": copy.deepcopy(inp["geometry_m"]), "timing": copy.deepcopy(inp["timing"]),
                "representation": representation, "result": response,
                "eligible": eligible, "certified": eligible and certified(response)}

    def screen_then_certify(self, cp, timing, representation, phase, parent=None,
                            rng_state=None, force_certify=False, rank=None):
        """Identical mandatory feasible-admission rule for both algorithms."""
        if self.mode == "all_c":
            return self.query(cp, timing, representation, "C4097", phase, rng_state)
        p = self.query(cp, timing, representation, "P100", phase+"/P", rng_state)
        if self.remaining <= 0:
            return p
        r = p["result"]
        better = parent is None or rank is None or rank(r) < rank(parent["result"])
        # Periodic reverse-alias rescue is the same query-index rule in both arms.
        rescue = self.used % 32 == 0 or self.incumbent is None
        if force_certify or (bool(r.get("feasible")) and better) or (not r.get("feasible") and rescue):
            return self.query(cp, timing, representation, "C4097", phase+"/C", rng_state)
        return p

    def checkpoint(self, algorithm_state=None):
        n = self.used
        path = self.outdir / ("checkpoint_%05d.json" % n)
        if path.exists():
            return
        if algorithm_state is None and self.checkpoint_callback:
            algorithm_state = self.checkpoint_callback()
        payload = {"used": n, "N_P": self.counts["P100"], "N_C": self.counts["C4097"],
                   "incumbent": self.incumbent, "selected_candidate": self.incumbent or self.best_failed,
                   "rng_and_algorithm_state": algorithm_state,
                   "trace_sha256": self.previous_hash, "pending_requests": list(self.pending),
                   "process_cpu_s": time.process_time()-self.start_cpu,
                   "wall_s": time.monotonic()-self.start_wall, "pause_wall_s": self.pause_wall_s}
        with path.open("xb") as f:
            f.write(canonical(payload)+b"\n")
            f.flush(); os.fsync(f.fileno())
        self.snapshots[str(n)] = str(path.name)
        os.fsync(self.fd)

    def record_decision(self, body):
        self._event({"type": "algorithm_decision", "used": self.used, **body})

    def close(self):
        if self.fd is not None:
            self._event({"type": "search_end", "used": self.used,
                         "N_P": self.counts["P100"], "N_C": self.counts["C4097"],
                         "incumbent": self._incumbent_ref(), "pending": list(self.pending)})
            os.fsync(self.fd); os.close(self.fd); self.fd = None


def read_events(path):
    previous = "0" * 64
    with Path(path).open("rb") as f:
        for i, line in enumerate(f):
            rec = json.loads(zlib.decompress(base64.b64decode(line)))
            h = rec.pop("sha256")
            if rec["event_index"] != i or rec["previous_sha256"] != previous or digest(rec) != h:
                raise AssertionError("Trace chain differs at event %d" % i)
            previous = h
            yield rec, h


def validate_trace(path, outdir=None):
    """Pure ledger reconstruction: no physics callbacks, no optimizer replay."""
    pending, p_seen = {}, {}
    counts = {"P100": 0, "C4097": 0}
    incumbent = None
    reconstructed = {}
    used = 0
    mode = None
    completed = 0
    cap = None
    for e, h in read_events(path):
        typ = e["type"]
        if typ == "header":
            mode = e["job"].get("contract_mode", "mixed")
            cap = int(e["job"].get("budget", 40000))
        elif typ == "reserve":
            used += 1
            assert e["used"] == used and used <= cap
            counts[e["mode"]] += 1
            assert e["N_P"] == counts["P100"] and e["N_C"] == counts["C4097"]
            assert e["input_sha256"] == digest(e["input"])
            pending[e["request_id"]] = e
        elif typ == "complete":
            reserve = pending.pop(e["request_id"])
            assert e["used"] == reserve["used"] and e["input_sha256"] == reserve["input_sha256"]
            response = unplain(e["response"])
            key = reserve["input_sha256"]
            if e["mode"] == "P100":
                p_seen[key] = e["request_id"]
            eligible = e["mode"] == "C4097" and (mode == "all_c" or key in p_seen)
            assert eligible == e["eligible_for_certified_archive"]
            if eligible and certified(response) and (incumbent is None or finite(response["energy_j"]) < finite(unplain(incumbent["evaluation"])["energy_j"])):
                incumbent = {"request_id": e["request_id"], **reserve["input"], "evaluation": e["response"]}
            expected = None if incumbent is None else {"request_id": incumbent["request_id"], "solution_sha256": digest(incumbent)}
            assert e["incumbent_after"] == expected
            completed += 1
            if used in MILESTONES or used == cap:
                reconstructed[str(used)] = canonical(incumbent)
        elif typ == "query_error":
            # A failed computation remains charged and is not a successful response.
            assert e["request_id"] in pending and e["charged"]
    equality = {}
    if outdir:
        for n, expected in reconstructed.items():
            cp = Path(outdir) / ("checkpoint_%05d.json" % int(n))
            if cp.exists():
                equality[n] = canonical(json.loads(cp.read_text())["incumbent"]) == expected
    return {"passed": not pending and all(equality.values()), "used": used,
            "N_P": counts["P100"], "N_C": counts["C4097"], "completed_queries": completed,
            "pending_or_error_requests": sorted(pending), "cutoff_byte_equal": bool(equality) and all(equality.values()),
            "checkpoint_equalities": equality, "selected_candidate": incumbent,
            "reconstructed_without_physics_calls": True}
