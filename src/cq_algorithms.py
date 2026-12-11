"""Scientific search policies for CQ40k-v1; no physics module imports.

MDE preserves the frozen independent-permutation mutation contract. A6 preserves
adaptive DE, stable-window coordinate refinement and the five-step projected
physical-energy clock policy. All physical information arrives through Ledger.
"""
from __future__ import annotations
import copy
import math
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from cq_contract import BudgetExhausted, certified, finite, plain

START = np.array([0., 0., 100.])
END = np.array([800., 800., 100.])
LIMIT = np.array([800., 800., 122.])


def clamped(n, degree):
    return np.r_[np.zeros(degree), np.linspace(0., 1., n-degree+1), np.ones(degree)]


def time_mass(b):
    knots = clamped(b, 2)
    return (knots[3:3+b]-knots[:b])/3.


def a6_rank(r):
    if r.get("feasible"):
        return (0., finite(r.get("energy_j")), 0.)
    violation = max(0., finite(r.get("violation")))
    if r.get("cert_status") == "data_unresolved":
        violation += finite(r.get("bound_shortfall", 0.), 0.)
    if r.get("cert_status") == "geometry_unresolved":
        violation += 1.e-9
    soft = finite(r.get("diagnostics193", {}).get("soft_window_deficit", 0.), 0.)
    return (1., violation+soft, finite(r.get("energy_j")))


def mde_rank(r):
    c = np.asarray(r.get("constraint_sums", [math.inf]*6), dtype=float)
    phi = float(np.dot(np.full(6, 1/6, dtype=np.float64), c)) if c.shape == (6,) else math.inf
    if r.get("feasible"):
        return (0., 0., finite(r.get("energy_j")))
    # Conservative unresolved certificates are infeasible even when raw samples
    # have zero C4..C9. Preserve the six raw sums, then resolve ties by energy.
    return (1., phi, finite(r.get("energy_j")))


def admissible(candidate):
    return not candidate["result"].get("feasible") or candidate.get("certified", False)


def points(x):
    return np.vstack((START, np.asarray(x).reshape(-1, 3)*LIMIT, END))


class InputRoute:
    """Visibility prior from explicit input geometry, without private physics.

    Unlike the historical route initializer, this class never evaluates the
    terrain function. Gaussian peak centres/scales define conservative geometric
    avoidance disks; the common paid oracle decides actual terrain feasibility.
    """
    def __init__(self, scenario):
        self.scenario = scenario
        self.nodes = np.asarray(scenario["nodes"], dtype=float)
        grid = np.array(np.meshgrid(np.linspace(0, 800, 25), np.linspace(0, 800, 25))).reshape(2, -1).T
        self.anchors = np.vstack((START[:2], self.nodes[:, :2], END[:2]))
        self.xy = np.vstack((self.anchors, grid))
        edges = cKDTree(self.xy).query_pairs(78., output_type="ndarray")
        a, b = self.xy[edges[:, 0]], self.xy[edges[:, 1]]
        keep = np.ones(len(edges), dtype=bool)
        for peak in scenario.get("peaks", []):
            cx, cy, sx, sy, height = peak
            if height <= LIMIT[2]:
                continue
            aa = (a-[cx, cy])/[sx, sy]
            ee = (b-a)/[sx, sy]
            t = np.clip(-(aa*ee).sum(1)/np.maximum((ee*ee).sum(1), 1.e-20), 0, 1)
            safe = np.sum((aa+t[:, None]*ee)**2, axis=1) > 1.25**2
            # A declared sensor inside a conservative disk remains reachable as
            # a geometric proposal; it receives no feasibility presumption.
            anchored = (edges[:, 0] < len(self.anchors)) | (edges[:, 1] < len(self.anchors))
            keep &= safe | anchored
        for cx, cy, radius in scenario.get("nfz", []):
            delta = b-a
            t = np.clip(((np.array([cx, cy])-a)*delta).sum(1)/np.maximum((delta*delta).sum(1), 1.e-20), 0, 1)
            keep &= np.linalg.norm(a+t[:, None]*delta-[cx, cy], axis=1) > radius+.5
        w = np.maximum(.001, np.linalg.norm(b-a, axis=1))
        graph = coo_matrix((w[keep], (edges[keep, 0], edges[keep, 1])), shape=(len(self.xy),)*2)
        self.dist, self.pred = dijkstra(graph.tocsr(), directed=False, indices=np.arange(len(self.anchors)), return_predecessors=True)
        direct = np.linalg.norm(self.anchors[:, None, :]-self.anchors[None, :, :], axis=2)
        self.metric = np.where(np.isfinite(self.dist[:, :len(self.anchors)]), self.dist[:, :len(self.anchors)], direct+3000.)

    def path(self, rng, vary=False):
        n = len(self.anchors)-1
        visit, remain = [0], list(range(1, n))
        while remain:
            cost = self.metric[visit[-1], remain]
            visit.append(remain.pop(int(np.argmin(cost*(rng.uniform(.85, 1.15, len(cost)) if vary else 1.)))))
        visit.append(n)
        for _ in range(n):
            changed = False
            for i in range(1, n-1):
                for j in range(i+1, n):
                    a, b, c, d = visit[i-1], visit[i], visit[j], visit[j+1]
                    if self.metric[a, c]+self.metric[b, d]+1.e-7 < self.metric[a, b]+self.metric[c, d]:
                        visit[i:j+1] = visit[i:j+1][::-1]; changed = True
            if not changed:
                break
        pieces = [self.anchors[0]]
        for i, j in zip(visit, visit[1:]):
            end, reverse = j, []
            while end != i and end >= 0:
                reverse.append(self.xy[end]); end = int(self.pred[i, end])
            pieces.extend(reversed(reverse) if end == i else [self.anchors[j]])
        xy = np.asarray(pieces)
        xy = xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1.e-7]]
        z = np.full(len(xy), 100.)
        for node in self.nodes:
            is_node = np.linalg.norm(xy-node[:2], axis=1) < 1.e-8
            z[is_node] = min(121., max(node[2]+rng.uniform(12., 35.), rng.uniform(30., 70.)))
        path = np.column_stack((xy, z)); path[0] = START; path[-1] = END
        return path


def initialize_a6(route, m, rng, vary=False, initializer_exponent=1.0):
    path = route.path(rng, vary)
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)**float(initializer_exponent)
    s = np.r_[0., np.cumsum(lengths)]; s /= s[-1]
    ts = np.linspace(0, 1, max(80, 4*m))
    target = np.column_stack([np.interp(ts, s, path[:, i]) for i in range(3)])
    prior = np.column_stack([np.interp(np.linspace(0, 1, m), s, path[:, i]) for i in range(3)])
    basis = BSpline.design_matrix(ts, clamped(m, 3), 3).toarray()
    design = basis[:, 1:-1]
    target -= basis[:, [0]]*START+basis[:, [-1]]*END
    fit = np.linalg.solve(design.T@design+.002*np.eye(m-2), design.T@target+.002*prior[1:-1])
    return np.clip(fit/LIMIT, 0., 1.).ravel()


def run_mde(job, ledger):
    """Frozen MDE operators with common charged screen/mandatory admission."""
    rng = np.random.Generator(np.random.PCG64(job["seed"]))
    m = int(job.get("m", 13)); n, dim = 20, 3*(m-2)+1
    lo = np.zeros(dim); hi = np.r_[np.tile(LIMIT, m-2), 500.]
    x = lo+rng.random((n, dim))*(hi-lo)
    values = []
    generation, trials = 0, 0
    state = {"algorithm": "MDE_CH_CQ40k_v1", "generation": 0, "trial": 0}
    ledger.checkpoint_callback = lambda: {**state, "rng": rng.bit_generator.state, "population": x.tolist(),
                                         "population_request_ids": [v["request_id"] for v in values]}
    def evaluate(v, phase, parent=None):
        cp = np.vstack((START, v[:-1].reshape(-1, 3), END))
        return ledger.screen_then_certify(cp, float(v[-1]), "global_bezier", phase,
                                          parent=parent, rng_state=rng.bit_generator.state, rank=mde_rank)
    for i in range(n):
        if ledger.remaining == 0:
            break
        v = evaluate(x[i], "initialization")
        # P-feasible without the final paid C cannot be used as feasible parent.
        if not admissible(v):
            v = copy.deepcopy(v); v["result"]["feasible"] = False; v["result"]["cert_status"] = "unadmitted_no_C_budget"
        values.append(v)
    x = x[:len(values)]
    while ledger.remaining and len(values) == n:
        generation += 1
        state["generation"] = generation
        donors = np.stack([rng.permutation(n) for _ in range(3)])
        mutant = np.clip(x[donors[0]]+.1*(x[donors[1]]-x[donors[2]]), lo, hi)
        mask = rng.random((n, dim)) < .5
        mask[np.arange(n), rng.integers(0, dim, size=n)] = True
        trial = np.where(mask, mutant, x)
        new_x, new_values = x.copy(), list(values)
        for i in range(n):
            if ledger.remaining == 0:
                break
            state["trial"] = trials
            candidate = evaluate(trial[i], "trial", values[i]); trials += 1
            replace = admissible(candidate) and mde_rank(candidate["result"]) < mde_rank(values[i]["result"])
            if replace:
                new_x[i], new_values[i] = trial[i], candidate
            ledger.record_decision({"algorithm": "MDE_CH", "generation": generation, "slot": i,
                                    "candidate_request_id": candidate["request_id"], "parent_request_id": values[i]["request_id"],
                                    "replaced": bool(replace)})
        x, values = new_x, new_values
    return {"algorithm": "MDE_CH_CQ40k_v1", "population_size": 20, "mutation_factor": .1,
            "crossover_rate": .5, "weights": [1/6]*6, "generations_completed_or_partial": generation,
            "trial_candidates": trials, "dimension": dim,
            "donor_contract": "three independent permutations, collisions retained per frozen local reimplementation",
            "initialization": "uniform full joint bounds", "endpoint_audit_in_search": False,
            "rng": plain(rng.bit_generator.state)}


class A6Clock:
    def __init__(self, ledger, scenario, rng, state):
        self.ledger, self.scenario, self.rng, self.state = ledger, scenario, rng, state
        self.b = min(12, len(scenario["nodes"])+4)
        self.mass = time_mass(self.b)
        self.demands = np.asarray(scenario["demands"])
        self.tmax = float(scenario.get("tmax", 500.))

    def _query(self, cp, coeff, mode, phase):
        self.state["active_clock"] = np.asarray(coeff).tolist()
        return self.ledger.query(cp, coeff, "a6", mode, phase, self.rng.bit_generator.state)

    def optimal_scale(self, cp, shape, cap=12, phase="clock", mode=None):
        mode = mode or ("C4097" if self.ledger.mode == "all_c" else "P100")
        start = self.ledger.used
        cap = min(int(cap), self.ledger.remaining)
        if cap < 1:
            raise BudgetExhausted()
        shape = np.asarray(shape, dtype=float); shape = shape/float(self.mass@shape)
        evaluated = []
        def probe(t):
            if self.ledger.used-start >= cap:
                raise BudgetExhausted()
            c = self._query(cp, shape*float(t), mode, phase)
            evaluated.append(c)
            return finite(c["result"]["energy_j"])
        probe(self.tmax)
        first = evaluated[-1]["result"]
        data = np.asarray(first.get("node_mbit", np.zeros(len(self.demands))))
        if mode == "C4097" and first.get("certified_lower_mbit") is not None:
            data = np.asarray(first["certified_lower_mbit"])
        ratios = np.divide(self.demands, data, out=np.full(len(data), np.inf), where=data>0)
        lower = min(self.tmax, max(1.e-6,
                    self.tmax*float(np.max(ratios))*(1+2.e-10),
                    self.tmax*finite(first.get("max_speed_m_s"))/30*(1+2.e-7),
                    self.tmax*math.sqrt(max(first.get("max_axis_acc_m_s2", [math.inf]))/2)*(1+2.e-7)))
        if lower < self.tmax and self.ledger.used-start < cap:
            probe(lower)
        remaining = cap-(self.ledger.used-start)
        if lower < self.tmax-1.e-8 and remaining >= 2 and finite(first.get("geometric_violation", 0.)) <= 1.e-13:
            try:
                minimize_scalar(probe, bounds=(lower, self.tmax), method="bounded",
                                options={"maxiter": remaining, "xatol": 1.e-7})
            except BudgetExhausted:
                pass
        return min(evaluated, key=lambda c: a6_rank(c["result"]))

    def certify_existing(self, candidate, phase, max_calls=None):
        if self.ledger.mode == "all_c" or self.ledger.remaining == 0:
            return candidate
        end = self.ledger.cap if max_calls is None else min(self.ledger.cap, self.ledger.used+int(max_calls))
        # Matching P input already appears in ledger, even when it was an earlier
        # scalar probe rather than the last probe.
        checked = self._query(candidate["cp"], candidate["timing"], "C4097", phase)
        r = checked["result"]
        if certified(r) or end-self.ledger.used < 2 or finite(r.get("geometric_violation", 0.)) > 1.e-13:
            return checked
        lower = np.asarray(r.get("certified_lower_mbit", []), dtype=float)
        if lower.shape != self.demands.shape or np.any(lower <= 0):
            return checked
        # One explicit search proposal from the already-paid conservative C
        # response. Certification itself never modifies the input clock.
        factor = max(1., float(np.max(self.demands/lower))*(1+2.e-10),
                     finite(r.get("max_speed_m_s"))/30.*(1+2.e-7),
                     math.sqrt(max(r.get("max_axis_acc_m_s2", [math.inf]))/2.)*(1+2.e-7))
        if not math.isfinite(factor) or factor <= 1. or float(r["duration_s"])*factor > self.tmax:
            return checked
        coeff = np.asarray(checked["timing"], dtype=float)*factor
        self._query(checked["cp"], coeff, "P100", phase+"/explicit_C_bound_scale_P")
        repaired = self._query(checked["cp"], coeff, "C4097", phase+"/explicit_C_bound_scale_C")
        keep = a6_rank(repaired["result"]) < a6_rank(checked["result"])
        self.ledger.record_decision({"algorithm":"A6_explicit_C_bound_scale", "maximum_repairs_per_admission":1,
            "source_C_request_id":checked["request_id"],"new_C_request_id":repaired["request_id"],
            "scale_factor":factor,"accepted":bool(keep),"extra_complete_queries":2})
        return repaired if keep else checked

    def allocate(self, cp, cap=72):
        end = min(self.ledger.cap, self.ledger.used+cap)
        baseline = self.optimal_scale(cp, np.ones(self.b), min(12, end-self.ledger.used), "uniform_scale")
        best = baseline
        if self.ledger.used < end:
            dense = self.certify_existing(baseline, "uniform_guidance_and_admission", end-self.ledger.used)
            best = dense
        else:
            return best
        radius = .17
        for step in range(5):
            if end-self.ledger.used < 5:
                break
            diag = best["result"].get("diagnostics193", {})
            coeff = np.asarray(best["timing"], dtype=float)
            gradient = np.asarray(diag.get("log_gradient", []), dtype=float)
            lower_matrix = np.asarray(diag.get("node_data_lower_coeff", []), dtype=float)
            if gradient.shape != (self.b,) or lower_matrix.shape != (len(self.demands), self.b):
                raise ValueError("Common paid C bundle lacks required A6 clock derivatives/bounds")
            direction = -gradient.copy()
            active = lower_matrix@coeff <= self.demands*1.03
            guards = [v*coeff for v in lower_matrix[active]]
            if self.mass@coeff >= .98*self.tmax:
                guards.append(-self.mass*coeff)
            for _ in range(4):
                for guard in guards:
                    dot = float(guard@direction)
                    if dot < 0:
                        direction -= dot*guard/max(1.e-20, float(guard@guard))
            norm = float(np.max(np.abs(direction)))
            if norm < 1.e-12:
                break
            shape = coeff*(1+radius*direction/norm)
            local = self.optimal_scale(cp, shape, min(12, end-self.ledger.used-1), "clock_local_%d" % step)
            if self.ledger.used < end:
                local = self.certify_existing(local, "clock_local_%d_admission" % step, end-self.ledger.used)
            improve = a6_rank(local["result"]) < a6_rank(best["result"])
            if improve:
                best = local; radius = min(.36, radius*1.3)
            else:
                radius *= .48
            self.ledger.record_decision({"algorithm": "A6_clock", "step": step,
                "candidate_request_id": local["request_id"], "accepted": bool(improve),
                "retained_request_id": best["request_id"], "uniform_baseline_request_id": baseline["request_id"]})
        best["uniform_baseline_request_id"] = dense["request_id"]
        best["uniform_screen_request_id"] = baseline["request_id"]
        return best


def run_a6(job, ledger):
    rng = np.random.default_rng(job["seed"])
    sc = ledger.scenario; m = int(job.get("m", 13)); nvar = 3*(m-2)
    route = InputRoute(sc)
    mutation_variant = job.get("geometry_mutation", "baseline")
    if mutation_variant not in ("baseline", "sobolev", "blocklocal"):
        raise ValueError("Unknown geometry mutation variant")
    sobolev = None
    if mutation_variant == "sobolev":
        # One-factor candidate: geometry proposal only. Endpoints are fixed and
        # represented by zero perturbations outside the interior coordinates.
        d2 = np.diff(np.eye(m), n=2, axis=0)[:, 1:-1]
        lap = d2.T@d2
        lap /= np.linalg.norm(lap, 2)
        sobolev = np.linalg.solve(np.eye(m-2)+3.*lap, np.eye(m-2))
    population = []
    trial = 0; fmean = .55; crmean = .8
    stable = 0; signature = None; radius = .025; local_index = 0
    local_trials = 0; local_wins = 0
    state = {"algorithm": "A6_CQ40k_v1", "trial": 0}
    ledger.checkpoint_callback = lambda: {**state, "rng": rng.bit_generator.state,
        "population": [{"x": p["x"].tolist(), "request_id": p["candidate"]["request_id"]} for p in population],
        "fmean": fmean, "crmean": crmean, "stable": stable, "radius": radius, "local_index": local_index}
    clock = A6Clock(ledger, sc, rng, state)
    while ledger.remaining:
        i = trial % 20; f, cr = fmean, crmean
        if len(population) < 20:
            x = initialize_a6(route, m, rng, trial > 0, job.get("initializer_exponent", 1.0))
            if trial:
                x = np.clip(x+rng.normal(0, .025 if trial<10 else .1, len(x)), 0, 1)
        else:
            ix = rng.choice(np.delete(np.arange(20), i), 3, replace=False)
            a, b, c = (population[j]["x"] for j in ix)
            f = float(np.clip(fmean+.12*rng.standard_cauchy(), .12, 1.))
            cr = float(np.clip(rng.normal(crmean, .1), .05, 1.))
            mask = rng.random(nvar)<cr; mask[rng.integers(nvar)] = True
            proposal = np.where(mask, a+f*(b-c), population[i]["x"])
            if sobolev is not None:
                delta = (proposal-population[i]["x"]).reshape(-1, 3)
                proposal = population[i]["x"]+(sobolev@delta).ravel()
            x = np.clip(proposal, 0, 1)
        local = ledger.incumbent is not None and stable >= 3 and trial % 5 in (0, 1)
        if local:
            local_trials += 1
            x = (np.asarray(ledger.incumbent["geometry_m"])[1:-1]/LIMIT).ravel()
            j = (local_index//2)%nvar
            # Resolution-scaled compact coordinate block; exact A6 at M<=13.
            width = (m-2+10)//11 if mutation_variant == "blocklocal" else 1
            if width == 1:
                x[j] = np.clip(x[j]+(radius if local_index%2 == 0 else -radius), 0, 1)
            else:
                start = min(max(j//3-(width-1)//2, 0), m-2-width)
                ids = 3*np.arange(start, start+width)+j%3
                step = (radius if local_index%2 == 0 else -radius)/math.sqrt(width)
                x[ids] = np.clip(x[ids]+step, 0, 1)
            local_index += 1
        state.update(trial=trial, active_geometry=x.tolist(), local=bool(local))
        previous = None if ledger.incumbent is None else ledger.incumbent["request_id"]
        candidate = clock.allocate(points(x), min(72, ledger.remaining))
        changed = ledger.incumbent is not None and ledger.incumbent["request_id"] != previous
        accept = admissible(candidate)
        replaced = False
        if accept:
            entry = {"x": x.copy(), "candidate": candidate}
            if len(population) < 20:
                population.append(entry); replaced = True
            elif a6_rank(candidate["result"]) < a6_rank(population[i]["candidate"]["result"]):
                population[i] = entry; replaced = True
                if not local:
                    fmean = .9*fmean+.1*f; crmean = .9*crmean+.1*cr
        if local:
            local_wins += int(changed)
            radius = float(np.clip(radius*(1.2 if changed else .94), .00015, .08))
        if ledger.incumbent is not None and trial % 20 == 19:
            fresh = ledger.incumbent["evaluation"].get("diagnostics193", {}).get("event_signature")
            stable = stable+1 if fresh == signature else 0
            signature = fresh
        ledger.record_decision({"algorithm": "A6_geometry", "trial": trial,
            "candidate_request_id": candidate["request_id"], "population_replaced": replaced,
            "archive_changed": changed, "local": bool(local)})
        trial += 1
    return {"algorithm": job["arm"], "geometry_trials": trial,
            "adaptive_F_mean": fmean, "adaptive_CR_mean": crmean,
            "geometry_local_trials": local_trials, "geometry_local_archive_wins": local_wins,
            "time_policy": "uniform incumbent + five projected physical-energy clock steps; every new clock is a complete charged query",
            "initializer": "published-input geometric visibility prior + open tour + chord-length ridge cubic B-spline fit",
            "initializer_exponent": job.get("initializer_exponent", 1.0),
            "geometry_mutation": mutation_variant,
            "sobolev_alpha": 3. if mutation_variant == "sobolev" else None,
            "common_event_signature_grid": 193, "rng": plain(rng.bit_generator.state)}


class A10NestedGeometry:
    """Exact nested uniform cubic subspace; the oracle always receives fine CPs."""
    def __init__(self, final_m):
        if final_m < 19 or (final_m - 3) % 2 != 0:
            raise ValueError("A11 requires fine_m >= 19 with even (fine_m - 3) for exact nested knot insertion")
        self.fine_m = int(final_m)
        self.coarse_m = (self.fine_m-3)//2+3
        coarse_knots = clamped(self.coarse_m, 3)
        fine_knots = clamped(self.fine_m, 3)
        basis = BSpline(coarse_knots, np.eye(self.coarse_m), 3)
        for knot in np.unique(fine_knots)[1:-1:2]:
            basis = basis.insert_knot(float(knot))
        if len(basis.c) != self.fine_m or not np.array_equal(basis.t, fine_knots):
            raise AssertionError("Nested knot insertion did not recover the exact fixed fine knots")
        self.P = np.asarray(basis.c, dtype=float)
        if np.any(self.P < 0.) or not np.allclose(self.P.sum(1), 1., rtol=0., atol=5e-16):
            raise AssertionError("B-spline prolongation must preserve convex bounds")
        self.interior = self.P[1:-1,1:-1]
        self.offset = self.P[1:-1,[0]]*(START/LIMIT)+self.P[1:-1,[-1]]*(END/LIMIT)
        self.restriction = np.linalg.pinv(self.interior)

    def lift_x(self, x):
        x = np.asarray(x, dtype=float).reshape(self.coarse_m-2, 3)
        return (self.interior@x+self.offset).ravel()

    def restrict_cp(self, cp):
        normalized = np.asarray(cp, dtype=float)[1:-1]/LIMIT
        return np.clip(self.restriction@(normalized-self.offset), 0., 1.).ravel()

    def lift_x_ortho_perturbed(self, x, rng, sigma=0.035):
        lifted = self.lift_x(x).reshape(self.fine_m - 2, 3)
        if not hasattr(self, "_ortho_proj"):
            q, _ = np.linalg.qr(self.interior)
            self._ortho_proj = np.eye(self.fine_m - 2) - q @ q.T
        noise = rng.normal(0.0, sigma, size=lifted.shape)
        ortho_noise = self._ortho_proj @ noise
        return np.clip(lifted + ortho_noise, 0.0, 1.0).ravel()


def a10_enabled(job, scenario):
    m = int(job["m"])
    return m >= 19 and (m - 3) % 2 == 0  # Demand-agnostic pure geometric-dimension trigger (zero Q branching)


def run_a10(job, ledger):
    if job.get("arm") not in ("A10_CoarseToFineGeometry", "A11_GeneralCoarseToFine", "A14_OrthogonalSubspaceLift") or job.get("candidate_mechanism") not in ("coarse_to_fine_geometry_v1", "general_coarse_to_fine_m19_v1", "orthogonal_subspace_lift_v1"):
        raise ValueError("A10 requires its explicit preregistered arm and mechanism")
    if job.get("geometry_mutation", "baseline") != "baseline":
        raise ValueError("A10 changes geometry parameterization only")
    if not a10_enabled(job, ledger.scenario):
        return run_a6(job, ledger)
    return _run_a10_enabled(job, ledger)


def _run_a10_enabled(job, ledger):
    rng = np.random.default_rng(job["seed"])
    sc = ledger.scenario; final_m = int(job["m"])
    geometry = A10NestedGeometry(final_m)
    m = geometry.coarse_m; nvar = 3*(m-2)
    transition_at = None
    route = InputRoute(sc)
    mutation_variant = job.get("geometry_mutation", "baseline")
    if mutation_variant not in ("baseline", "sobolev", "blocklocal"):
        raise ValueError("Unknown geometry mutation variant")
    sobolev = None
    if mutation_variant == "sobolev":
        # One-factor candidate: geometry proposal only. Endpoints are fixed and
        # represented by zero perturbations outside the interior coordinates.
        d2 = np.diff(np.eye(m), n=2, axis=0)[:, 1:-1]
        lap = d2.T@d2
        lap /= np.linalg.norm(lap, 2)
        sobolev = np.linalg.solve(np.eye(m-2)+3.*lap, np.eye(m-2))
    population = []
    trial = 0; fmean = .55; crmean = .8
    stable = 0; signature = None; radius = .025; local_index = 0
    local_trials = 0; local_wins = 0
    state = {"algorithm": "A6_CQ40k_v1", "trial": 0}
    ledger.checkpoint_callback = lambda: {**state, "rng": rng.bit_generator.state,
        "population": [{"x": p["x"].tolist(), "request_id": p["candidate"]["request_id"]} for p in population],
        "fmean": fmean, "crmean": crmean, "stable": stable, "radius": radius, "local_index": local_index,
        "geometry_m_active": m, "geometry_m_final":final_m, "prolongation_at_query":transition_at}
    clock = A6Clock(ledger, sc, rng, state)
    adaptive_mode = (job.get("arm") == "A14_OrthogonalSubspaceLift")
    coarse_hist = []  # (query_used, incumbent_energy_j)
    prolong_reason = None
    while ledger.remaining:
        should_prolong = False
        if m != final_m:
            if ledger.incumbent is not None:
                e_cur = float(ledger.incumbent["evaluation"]["energy_j"])
                if not coarse_hist or ledger.used - coarse_hist[-1][0] >= 250 or e_cur < coarse_hist[-1][1]:
                    coarse_hist.append((ledger.used, e_cur))
            if ledger.used >= 20000:
                should_prolong = True; prolong_reason = "cap_20000"
            elif adaptive_mode and ledger.used >= 2000 and ledger.incumbent is None:
                should_prolong = True; prolong_reason = "coarse_infeasible_rescue_2k"
            elif adaptive_mode and ledger.used >= 6000 and ledger.incumbent is not None:
                past = [e for (q_h, e) in coarse_hist if q_h <= ledger.used - 4000]
                if past:
                    e_past = min(past)
                    e_now = float(ledger.incumbent["evaluation"]["energy_j"])
                    rel_imp = (e_past - e_now) / max(e_past, 1e-9)
                    if rel_imp < 0.005:
                        should_prolong = True; prolong_reason = "coarse_stagnation_lt_0p5pct_over_4k"
        if m != final_m and should_prolong:
            best_idx = min(range(len(population)), key=lambda idx: a6_rank(population[idx]["candidate"]["result"])) if population else -1
            for idx, member in enumerate(population):
                if idx == best_idx or not adaptive_mode:
                    member["x"] = geometry.lift_x(member["x"])
                else:
                    member["x"] = geometry.lift_x_ortho_perturbed(member["x"], rng, sigma=0.035)
            m = final_m; nvar = 3*(m-2); transition_at = ledger.used
            ledger.record_decision({"algorithm":"A10_exact_prolongation", "transition_at_query":ledger.used,
                "coarse_m":geometry.coarse_m,"fine_m":final_m,"re_evaluated_scores":0,
                "physical_calls":0, "reason": prolong_reason, "ortho_rank_restored": bool(adaptive_mode)})
        i = trial % 20; f, cr = fmean, crmean
        if len(population) < 20:
            x = initialize_a6(route, m, rng, trial > 0, job.get("initializer_exponent", 1.0))
            if trial:
                x = np.clip(x+rng.normal(0, .025 if trial<10 else .1, len(x)), 0, 1)
        else:
            ix = rng.choice(np.delete(np.arange(20), i), 3, replace=False)
            a, b, c = (population[j]["x"] for j in ix)
            f = float(np.clip(fmean+.12*rng.standard_cauchy(), .12, 1.))
            cr = float(np.clip(rng.normal(crmean, .1), .05, 1.))
            mask = rng.random(nvar)<cr; mask[rng.integers(nvar)] = True
            proposal = np.where(mask, a+f*(b-c), population[i]["x"])
            if sobolev is not None:
                delta = (proposal-population[i]["x"]).reshape(-1, 3)
                proposal = population[i]["x"]+(sobolev@delta).ravel()
            x = np.clip(proposal, 0, 1)
        local = ledger.incumbent is not None and stable >= 3 and trial % 5 in (0, 1)
        if local:
            local_trials += 1
            x = (geometry.restrict_cp(ledger.incumbent["geometry_m"]) if m != final_m else
                 (np.asarray(ledger.incumbent["geometry_m"])[1:-1]/LIMIT).ravel())
            j = (local_index//2)%nvar
            # Resolution-scaled compact coordinate block; exact A6 at M<=13.
            width = (m-2+10)//11 if mutation_variant == "blocklocal" else 1
            if width == 1:
                x[j] = np.clip(x[j]+(radius if local_index%2 == 0 else -radius), 0, 1)
            else:
                start = min(max(j//3-(width-1)//2, 0), m-2-width)
                ids = 3*np.arange(start, start+width)+j%3
                step = (radius if local_index%2 == 0 else -radius)/math.sqrt(width)
                x[ids] = np.clip(x[ids]+step, 0, 1)
            local_index += 1
        state.update(trial=trial, active_geometry=x.tolist(), local=bool(local))
        previous = None if ledger.incumbent is None else ledger.incumbent["request_id"]
        cp = points(geometry.lift_x(x)) if m != final_m else points(x)
        allowance = min(72, ledger.remaining, 20000-ledger.used) if m != final_m else min(72, ledger.remaining)
        candidate = clock.allocate(cp, allowance)
        changed = ledger.incumbent is not None and ledger.incumbent["request_id"] != previous
        accept = admissible(candidate)
        replaced = False
        if accept:
            entry = {"x": x.copy(), "candidate": candidate}
            if len(population) < 20:
                population.append(entry); replaced = True
            elif a6_rank(candidate["result"]) < a6_rank(population[i]["candidate"]["result"]):
                population[i] = entry; replaced = True
                if not local:
                    fmean = .9*fmean+.1*f; crmean = .9*crmean+.1*cr
        if local:
            local_wins += int(changed)
            radius = float(np.clip(radius*(1.2 if changed else .94), .00015, .08))
        if ledger.incumbent is not None and trial % 20 == 19:
            fresh = ledger.incumbent["evaluation"].get("diagnostics193", {}).get("event_signature")
            stable = stable+1 if fresh == signature else 0
            signature = fresh
        ledger.record_decision({"algorithm": "A6_geometry", "trial": trial,
            "candidate_request_id": candidate["request_id"], "population_replaced": replaced,
            "archive_changed": changed, "local": bool(local)})
        trial += 1
    return {"algorithm": job["arm"], "geometry_trials": trial,
            "adaptive_F_mean": fmean, "adaptive_CR_mean": crmean,
            "geometry_local_trials": local_trials, "geometry_local_archive_wins": local_wins,
            "time_policy": "uniform incumbent + five projected physical-energy clock steps; every new clock is a complete charged query",
            "initializer": "published-input geometric visibility prior + open tour + chord-length ridge cubic B-spline fit",
            "geometry_parameterization":"nested cubic coarse-to-fine; exact knot-insertion prolongation at query 20000",
            "coarse_m":geometry.coarse_m,"fine_m":final_m,"prolongation_at_query":transition_at,"prolongation_reason":prolong_reason,
            "initializer_exponent": job.get("initializer_exponent", 1.0),
            "geometry_mutation": mutation_variant,
            "sobolev_alpha": 3. if mutation_variant == "sobolev" else None,
            "common_event_signature_grid": 193, "rng": plain(rng.bit_generator.state)}
