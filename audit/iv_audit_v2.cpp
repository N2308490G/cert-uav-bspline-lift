// Strict outward-rounded IEEE-754 interval arithmetic audit (v2: simultaneous de Casteljau on (c,d,dd,w,dw)
// to eliminate O(4^depth) interval dependency blowup, plus exact B-spline convex hull intersection).
// Compiled with: g++ -O2 -std=c++17 -frounding-math -fno-fast-math -ffp-contract=off -pthread
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

#pragma STDC FENV_ACCESS ON

static constexpr double INF = std::numeric_limits<double>::infinity();

static inline double add_up(double a, double b) { volatile double x = a, y = b; return x + y; }
static inline double add_dn(double a, double b) { volatile double x = -a, y = -b; return -(x + y); }
static inline double sub_up(double a, double b) { volatile double x = a, y = b; return x - y; }
static inline double sub_dn(double a, double b) { volatile double x = -a, y = b; return -(x + y); }
static inline double mul_up(double a, double b) { volatile double x = a, y = b; return x * y; }
static inline double mul_dn(double a, double b) { volatile double x = -a, y = b; return -(x * y); }
static inline double div_up(double a, double b) { volatile double x = a, y = b; return x / y; }
static inline double div_dn(double a, double b) { volatile double x = -a, y = b; return -(x / y); }

static inline double bump_dn(double x, int ulps = 8) {
    if (!std::isfinite(x)) return x;
    for (int i = 0; i < ulps; ++i) x = std::nextafter(x, -INF);
    return x;
}
static inline double bump_up(double x, int ulps = 8) {
    if (!std::isfinite(x)) return x;
    for (int i = 0; i < ulps; ++i) x = std::nextafter(x, INF);
    return x;
}
static inline double sqrt_up(double a) {
    if (a <= 0.0) return 0.0;
    volatile double x = a;
    return std::sqrt(x);
}
static inline double sqrt_dn(double a) {
    if (a <= 0.0) return 0.0;
    volatile double x = a;
    double s = std::sqrt(x);
    while (s > 0.0 && mul_up(s, s) > a) s = std::nextafter(s, 0.0);
    return s;
}
static inline double exp_dn(double a) {
    std::fesetround(FE_TONEAREST); volatile double x = a; double r = std::exp(x); std::fesetround(FE_UPWARD);
    return std::max(0.0, bump_dn(r, 8));
}
static inline double exp_up(double a) {
    std::fesetround(FE_TONEAREST); volatile double x = a; double r = std::exp(x); std::fesetround(FE_UPWARD);
    return bump_up(r, 8);
}
static inline double log_dn(double a) {
    std::fesetround(FE_TONEAREST); volatile double x = a; double r = std::log(x); std::fesetround(FE_UPWARD);
    return bump_dn(r, 8);
}
static inline double log_up(double a) {
    std::fesetround(FE_TONEAREST); volatile double x = a; double r = std::log(x); std::fesetround(FE_UPWARD);
    return bump_up(r, 8);
}
static inline double log1p_dn(double a) {
    std::fesetround(FE_TONEAREST); volatile double x = a; double r = std::log1p(x); std::fesetround(FE_UPWARD);
    return bump_dn(r, 8);
}
static inline double atan2_dn(double y, double x) {
    std::fesetround(FE_TONEAREST); volatile double vy = y, vx = x; double r = std::atan2(vy, vx); std::fesetround(FE_UPWARD);
    return bump_dn(r, 8);
}

struct IV {
    double lo, hi;
    IV() : lo(0.0), hi(0.0) {}
    IV(double v) : lo(v), hi(v) {}
    IV(double l, double h) : lo(l), hi(h) {}
};
static inline IV iv_add(IV a, IV b) { return IV(add_dn(a.lo, b.lo), add_up(a.hi, b.hi)); }
static inline IV iv_sub(IV a, IV b) { return IV(sub_dn(a.lo, b.hi), sub_up(a.hi, b.lo)); }
static inline IV iv_mul(IV a, IV b) {
    double l1 = mul_dn(a.lo, b.lo), l2 = mul_dn(a.lo, b.hi), l3 = mul_dn(a.hi, b.lo), l4 = mul_dn(a.hi, b.hi);
    double u1 = mul_up(a.lo, b.lo), u2 = mul_up(a.lo, b.hi), u3 = mul_up(a.hi, b.lo), u4 = mul_up(a.hi, b.hi);
    return IV(std::min({l1, l2, l3, l4}), std::max({u1, u2, u3, u4}));
}
static inline IV iv_div(IV a, IV b) {
    assert(b.lo > 0.0 || b.hi < 0.0);
    double l1 = div_dn(a.lo, b.lo), l2 = div_dn(a.lo, b.hi), l3 = div_dn(a.hi, b.lo), l4 = div_dn(a.hi, b.hi);
    double u1 = div_up(a.lo, b.lo), u2 = div_up(a.lo, b.hi), u3 = div_up(a.hi, b.lo), u4 = div_up(a.hi, b.hi);
    return IV(std::min({l1, l2, l3, l4}), std::max({u1, u2, u3, u4}));
}
static inline IV iv_exp(IV a) { return IV(exp_dn(a.lo), exp_up(a.hi)); }
static inline IV iv_log(IV a) { assert(a.lo > 0.0); return IV(log_dn(a.lo), log_up(a.hi)); }
static inline IV iv_half_sum(IV a, IV b) {
    return IV(mul_dn(0.5, add_dn(a.lo, b.lo)), mul_up(0.5, add_up(a.hi, b.hi)));
}
static inline IV iv_intersect(IV a, IV b) {
    double l = std::max(a.lo, b.lo), h = std::min(a.hi, b.hi);
    assert(l <= h);
    return IV(l, h);
}

static inline IV pi_iv() { double p = 3.14159265358979323846; return IV(std::nextafter(p, -INF), std::nextafter(p, INF)); }
static inline IV log2_iv() { return iv_log(IV(2.0)); }
static inline IV snr0_iv() { return iv_exp(iv_mul(IV(5.25), iv_log(IV(10.0)))); }
static inline IV dec_06_iv() { return iv_div(IV(3.0), IV(5.0)); }
static inline IV dec_02_iv() { return iv_div(IV(1.0), IV(5.0)); }
static inline IV dec_08_iv() { return iv_div(IV(4.0), IV(5.0)); }
static inline IV dec_23_iv() { return iv_div(IV(23.0), IV(10.0)); }

using IV3 = std::array<IV, 3>;
using IVCurve = std::vector<IV3>;
using IVClock = std::array<IV, 3>;
using IVDClock = std::array<IV, 2>;

struct MappingIV {
    int m, b, ns;
    std::vector<IV> du;
    std::vector<std::array<std::vector<IV>, 4>> G;
    std::vector<std::array<std::vector<IV>, 3>> W;
};

struct TrajInput {
    std::string job_id, arm, rep;
    int k, q_mbit, seed, m, b, np, nf;
    double tmax;
    std::vector<std::array<double, 3>> cp;
    std::vector<double> timing;
    std::vector<std::array<double, 3>> nodes;
    std::vector<double> demands, thresholds, shifts, shadow_db;
    std::vector<std::array<double, 5>> peaks;
    std::vector<std::array<double, 3>> nfz;
};

struct AuditResult {
    std::string job_id, arm, rep;
    int k, q_mbit, seed, m;
    bool endpoints_exact = false;
    bool cp_box_exact = false;
    bool duration_strict = false;
    bool geom_strict_zero_tol = false;
    bool geom_contract_tol = false;
    bool data_strict_zero_tol = false;
    int data_level_passed = -1;
    bool all_strict_zero_tol = false;
    bool all_contract_tol = false;
    double T_hi = 0.0;
    double margin_duration_s = 0.0;
    double margin_box_m = INF;
    double margin_clearance_m = INF;
    double margin_nfz_m = INF;
    double margin_speed_m_s = INF;
    double margin_acc_m_s2 = INF;
    double margin_data_mbit = INF;
    double min_clock_lo = INF;
    int max_geom_depth_used = 0;
    uint64_t geom_leaves = 0;
    uint64_t data_leaves = 0;
};

static inline std::pair<IVCurve, IVCurve> split_curve_iv(const IVCurve& p) {
    int n = (int)p.size() - 1;
    IVCurve work = p, l(p.size()), r(p.size());
    for (int j = 0; j <= n; ++j) {
        l[j] = work[0];
        r[n - j] = work[n - j];
        for (int i = 0; i < n - j; ++i)
            for (int a = 0; a < 3; ++a)
                work[i][a] = iv_half_sum(work[i][a], work[i + 1][a]);
    }
    return {l, r};
}
static inline std::pair<IVClock, IVClock> split_clock_iv(const IVClock& w) {
    IV a = iv_half_sum(w[0], w[1]);
    IV b = iv_half_sum(w[1], w[2]);
    IV m = iv_half_sum(a, b);
    return {{w[0], a, m}, {m, b, w[2]}};
}
static inline std::pair<IVDClock, IVDClock> split_dclock_iv(const IVDClock& dw) {
    IV m = iv_half_sum(dw[0], dw[1]);
    return {{dw[0], m}, {m, dw[1]}};
}
static inline IVCurve deriv_curve_iv(const IVCurve& p, const IV& du) {
    int deg = (int)p.size() - 1;
    IV scale = iv_div(IV((double)deg), du);
    IVCurve d(deg);
    for (int i = 0; i < deg; ++i)
        for (int j = 0; j < 3; ++j)
            d[i][j] = iv_mul(scale, iv_sub(p[i + 1][j], p[i][j]));
    return d;
}
static inline double sep_dn(double v, double lo, double hi) {
    return std::max({0.0, sub_dn(lo, v), sub_dn(v, hi)});
}

struct PieceIV {
    IV du;
    IVCurve p, d, dd; // exact Bezier pieces for q(u), q'(u), q''(u) wrt u!
    IVClock w;
    IVDClock dw;      // exact Bezier piece for tau'(u) wrt u!
};

struct LeafMargins {
    double box = INF, clearance = INF, nfz = INF, speed = INF, acc = INF, min_clk = INF;
    bool strict_ok = true, contract_ok = true;
    int max_depth = 0;
    uint64_t leaves = 0;
};

static void check_enclosure_iv(
    const IVCurve& c, const IVCurve& d, const IVCurve& dd,
    const IVClock& w, const IVDClock& dw,
    int depth, int max_depth, const TrajInput& tr, LeafMargins& out)
{
    double lo[3] = {c[0][0].lo, c[0][1].lo, c[0][2].lo};
    double hi[3] = {c[0][0].hi, c[0][1].hi, c[0][2].hi};
    for (size_t i = 1; i < c.size(); ++i)
        for (int j = 0; j < 3; ++j) { lo[j] = std::min(lo[j], c[i][j].lo); hi[j] = std::max(hi[j], c[i][j].hi); }

    double g_hi = 0.0;
    for (const auto& pk : tr.peaks) {
        double dx_lo = sep_dn(pk[0], lo[0], hi[0]);
        double dy_lo = sep_dn(pk[1], lo[1], hi[1]);
        double ux = div_dn(dx_lo, pk[2]), uy = div_dn(dy_lo, pk[3]);
        double arg_lo = mul_dn(0.5, add_dn(mul_dn(ux, ux), mul_dn(uy, uy)));
        g_hi = add_up(g_hi, mul_up(pk[4], exp_up(-arg_lo)));
    }

    double m_box = std::min({lo[0], sub_dn(800.0, hi[0]), lo[1], sub_dn(800.0, hi[1]), sub_dn(122.0, hi[2])});
    double m_clr = sub_dn(sub_dn(lo[2], g_hi), 0.5);

    double m_nfz = INF;
    for (const auto& o : tr.nfz) {
        double dx_lo = sep_dn(o[0], lo[0], hi[0]), dy_lo = sep_dn(o[1], lo[1], hi[1]);
        m_nfz = std::min(m_nfz, sub_dn(sqrt_dn(add_dn(mul_dn(dx_lo, dx_lo), mul_dn(dy_lo, dy_lo))), o[2]));
    }

    double wl_lo = std::min({w[0].lo, w[1].lo, w[2].lo});
    double wh_hi = std::max({w[0].hi, w[1].hi, w[2].hi});

    double m_spd = -INF, m_acc = -INF;
    if (wl_lo > 0.0) {
        double spd_hi = 0.0;
        for (size_t r = 0; r < d.size(); ++r) {
            double s2_hi = 0.0;
            for (int j = 0; j < 3; ++j) {
                double mag = std::max(std::abs(d[r][j].lo), std::abs(d[r][j].hi));
                s2_hi = add_up(s2_hi, mul_up(mag, mag));
            }
            spd_hi = std::max(spd_hi, div_up(sqrt_up(s2_hi), wl_lo));
        }
        m_spd = sub_dn(30.0, spd_hi);

        IV dw_iv(std::min(dw[0].lo, dw[1].lo), std::max(dw[0].hi, dw[1].hi));
        IV w_iv(wl_lo, wh_hi);
        double wl3_lo = mul_dn(mul_dn(wl_lo, wl_lo), wl_lo);

        double acc_hi = 0.0;
        for (int j = 0; j < 3; ++j) {
            double vl = d[0][j].lo, vh = d[0][j].hi;
            for (size_t r = 1; r < d.size(); ++r) { vl = std::min(vl, d[r][j].lo); vh = std::max(vh, d[r][j].hi); }
            double al = dd[0][j].lo, ah = dd[0][j].hi;
            for (size_t r = 1; r < dd.size(); ++r) { al = std::min(al, dd[r][j].lo); ah = std::max(ah, dd[r][j].hi); }
            IV num = iv_sub(iv_mul(IV(al, ah), w_iv), iv_mul(IV(vl, vh), dw_iv));
            double num_hi = std::max(std::abs(num.lo), std::abs(num.hi));
            acc_hi = std::max(acc_hi, div_up(num_hi, wl3_lo));
        }
        m_acc = sub_dn(2.0, acc_hi);
    }

    bool leaf_strict = (wl_lo > 0.0 && m_box >= 0.0 && m_clr >= 0.0 && m_nfz >= 0.0 && m_spd >= 0.0 && m_acc >= 0.0);
    if (leaf_strict || depth >= max_depth) {
        out.leaves++;
        out.max_depth = std::max(out.max_depth, depth);
        out.min_clk = std::min(out.min_clk, wl_lo);
        out.box = std::min(out.box, m_box);
        out.clearance = std::min(out.clearance, m_clr);
        out.nfz = std::min(out.nfz, m_nfz);
        out.speed = std::min(out.speed, m_spd);
        out.acc = std::min(out.acc, m_acc);
        if (!leaf_strict) {
            out.strict_ok = false;
            constexpr double TOL = 1e-8;
            bool leaf_tol = (wl_lo > 0.0 && m_box >= -TOL && m_clr >= -TOL && m_nfz >= -TOL && m_spd >= -TOL && m_acc >= -TOL);
            if (!leaf_tol) out.contract_ok = false;
        }
        return;
    }

    auto [cl, cr] = split_curve_iv(c);
    auto [dl, dr] = split_curve_iv(d);
    auto [ddl, ddr] = split_curve_iv(dd);
    auto [wl, wr] = split_clock_iv(w);
    auto [dwl, dwr] = split_dclock_iv(dw);
    check_enclosure_iv(cl, dl, ddl, wl, dwl, depth + 1, max_depth, tr, out);
    check_enclosure_iv(cr, dr, ddr, wr, dwr, depth + 1, max_depth, tr, out);
}

static void databound_iv(
    const IVCurve& c, const IVClock& w, const IV& du, int depth,
    const TrajInput& tr, const IV& snr0, const std::vector<IV>& gains,
    const IV& pi_const, const IV& ln2_const, const IV& c06, const IV& c02, const IV& c08, const IV& c23,
    std::vector<double>& lower_out, uint64_t& leaves)
{
    if (depth > 0) {
        auto [cl, cr] = split_curve_iv(c);
        auto [wl, wr] = split_clock_iv(w);
        IV half_du(mul_dn(0.5, du.lo), mul_up(0.5, du.hi));
        databound_iv(cl, wl, half_du, depth - 1, tr, snr0, gains, pi_const, ln2_const, c06, c02, c08, c23, lower_out, leaves);
        databound_iv(cr, wr, half_du, depth - 1, tr, snr0, gains, pi_const, ln2_const, c06, c02, c08, c23, lower_out, leaves);
        return;
    }
    leaves++;
    double lo[3] = {c[0][0].lo, c[0][1].lo, c[0][2].lo};
    double hi[3] = {c[0][0].hi, c[0][1].hi, c[0][2].hi};
    for (size_t i = 1; i < c.size(); ++i)
        for (int j = 0; j < 3; ++j) { lo[j] = std::min(lo[j], c[i][j].lo); hi[j] = std::max(hi[j], c[i][j].hi); }
    double mass_lo = iv_div(iv_mul(du, iv_add(iv_add(w[0], w[1]), w[2])), IV(3.0)).lo;
    if (mass_lo <= 0.0) return;
    IV deg_per_rad = iv_div(IV(180.0), pi_const);

    for (int k = 0; k < tr.k; ++k) {
        const auto& nd = tr.nodes[k];
        IV dx = iv_sub(IV(lo[0], hi[0]), IV(nd[0]));
        IV dy = iv_sub(IV(lo[1], hi[1]), IV(nd[1]));
        IV dz = iv_sub(IV(lo[2], hi[2]), IV(nd[2]));
        double near_x = std::max({0.0, -dx.hi, dx.lo}), near_y = std::max({0.0, -dy.hi, dy.lo});
        double far_x = std::max(std::abs(dx.lo), std::abs(dx.hi)), far_y = std::max(std::abs(dy.lo), std::abs(dy.hi)), far_z = std::max(std::abs(dz.lo), std::abs(dz.hi));
        double h_lo = sqrt_dn(add_dn(mul_dn(near_x, near_x), mul_dn(near_y, near_y)));
        double h_hi = sqrt_up(add_up(mul_up(far_x, far_x), mul_up(far_y, far_y)));
        double d_hi = std::max(1e-12, sqrt_up(add_up(mul_up(h_hi, h_hi), mul_up(far_z, far_z))));
        double ang_rad_lo = atan2_dn(dz.lo, (dz.lo >= 0.0) ? h_hi : h_lo);
        double ang_deg_lo = iv_mul(IV(ang_rad_lo), deg_per_rad).lo;
        IV exp_arg = iv_sub(iv_mul(IV(-c06.hi, -c06.lo), iv_sub(IV(ang_deg_lo), IV(10.0))), IV(tr.shifts[k]));
        double los_lo = iv_div(IV(1.0), iv_add(IV(1.0), iv_mul(IV(10.0), iv_exp(exp_arg)))).lo;
        double d_pow_hi = iv_exp(iv_mul(c23, iv_log(IV(d_hi)))).hi;
        double eff_snr_lo = iv_div(iv_mul(iv_mul(snr0, gains[k]), iv_add(c02, iv_mul(c08, IV(los_lo)))), IV(d_pow_hi)).lo;
        if (eff_snr_lo <= 0.0) continue;
        double r_lo = iv_div(IV(log1p_dn(eff_snr_lo)), ln2_const).lo;
        if (r_lo >= tr.thresholds[k]) lower_out[k] = add_dn(lower_out[k], mul_dn(mass_lo, r_lo));
    }
}

static AuditResult audit_one(const TrajInput& tr, const std::map<std::pair<int,int>, MappingIV>& maps) {
    std::fesetround(FE_UPWARD);
    AuditResult res;
    res.job_id = tr.job_id; res.arm = tr.arm; res.rep = tr.rep;
    res.k = tr.k; res.q_mbit = tr.q_mbit; res.seed = tr.seed; res.m = tr.m;

    res.endpoints_exact = (
        tr.cp.front()[0] == 0.0 && tr.cp.front()[1] == 0.0 && tr.cp.front()[2] == 100.0 &&
        tr.cp.back()[0] == 800.0 && tr.cp.back()[1] == 800.0 && tr.cp.back()[2] == 100.0
    );

    // Exact global convex hull of raw control points (valid for BOTH B-spline and global Bezier,
    // since both bases are nonnegative and form an exact partition of unity!)
    double cp_lo[3] = {tr.cp[0][0], tr.cp[0][1], tr.cp[0][2]};
    double cp_hi[3] = {tr.cp[0][0], tr.cp[0][1], tr.cp[0][2]};
    for (const auto& pt : tr.cp)
        for (int j = 0; j < 3; ++j) { cp_lo[j] = std::min(cp_lo[j], pt[j]); cp_hi[j] = std::max(cp_hi[j], pt[j]); }
    res.cp_box_exact = (cp_lo[0] >= 0.0 && cp_hi[0] <= 800.0 && cp_lo[1] >= 0.0 && cp_hi[1] <= 800.0 && cp_lo[2] >= 0.0 && cp_hi[2] <= 122.0);
    IV global_hull[3] = {IV(cp_lo[0], cp_hi[0]), IV(cp_lo[1], cp_hi[1]), IV(cp_lo[2], cp_hi[2])};

    std::vector<PieceIV> pieces;
    if (tr.rep == "global_bezier") {
        PieceIV s;
        s.du = IV(1.0);
        s.p.resize(tr.m);
        for (int i = 0; i < tr.m; ++i)
            for (int j = 0; j < 3; ++j) s.p[i][j] = IV(tr.cp[i][j]);
        s.d = deriv_curve_iv(s.p, s.du);
        s.dd = deriv_curve_iv(s.d, s.du);
        double T0 = tr.timing[0];
        s.w = {IV(T0), IV(T0), IV(T0)};
        s.dw = {IV(0.0), IV(0.0)};
        pieces.push_back(std::move(s));
    } else {
        const auto& mp = maps.at({tr.m, tr.b});
        pieces.resize(mp.ns);
        for (int s = 0; s < mp.ns; ++s) {
            pieces[s].du = mp.du[s];
            pieces[s].p.resize(4);
            for (int r = 0; r < 4; ++r) {
                for (int j = 0; j < 3; ++j) {
                    IV acc(0.0);
                    for (int i = 0; i < tr.m; ++i)
                        acc = iv_add(acc, iv_mul(mp.G[s][r][i], IV(tr.cp[i][j])));
                    // Intersect with exact global B-spline convex hull (sound: both enclose true Bezier ctrl pt?
                    // Wait: interior Bezier ctrl pts b1, b2 of a cubic B-spline piece are ALSO convex combinations
                    // of the B-spline control points (G_s has all entries >= 0 and row sums == 1 via Boehm/blossoming)!
                    // So intersecting with global_hull is 100% mathematically exact!)
                    pieces[s].p[r][j] = iv_intersect(acc, global_hull[j]);
                }
            }
            pieces[s].d = deriv_curve_iv(pieces[s].p, pieces[s].du);
            pieces[s].dd = deriv_curve_iv(pieces[s].d, pieces[s].du);
            for (int r = 0; r < 3; ++r) {
                IV acc(0.0);
                for (int i = 0; i < tr.b; ++i)
                    acc = iv_add(acc, iv_mul(mp.W[s][r][i], IV(tr.timing[i])));
                pieces[s].w[r] = acc;
            }
            pieces[s].dw[0] = iv_div(iv_mul(IV(2.0), iv_sub(pieces[s].w[1], pieces[s].w[0])), pieces[s].du);
            pieces[s].dw[1] = iv_div(iv_mul(IV(2.0), iv_sub(pieces[s].w[2], pieces[s].w[1])), pieces[s].du);
        }
    }

    IV T_iv(0.0);
    for (const auto& s : pieces)
        T_iv = iv_add(T_iv, iv_div(iv_mul(s.du, iv_add(iv_add(s.w[0], s.w[1]), s.w[2])), IV(3.0)));
    res.T_hi = T_iv.hi;
    res.margin_duration_s = sub_dn(tr.tmax, T_iv.hi);
    res.duration_strict = (res.margin_duration_s >= 0.0);

    LeafMargins lm;
    for (const auto& s : pieces)
        check_enclosure_iv(s.p, s.d, s.dd, s.w, s.dw, 0, 22, tr, lm);
    res.geom_strict_zero_tol = lm.strict_ok;
    res.geom_contract_tol = lm.contract_ok;
    res.margin_box_m = lm.box;
    res.margin_clearance_m = lm.clearance;
    res.margin_nfz_m = lm.nfz;
    res.margin_speed_m_s = lm.speed;
    res.margin_acc_m_s2 = lm.acc;
    res.min_clock_lo = lm.min_clk;
    res.max_geom_depth_used = lm.max_depth;
    res.geom_leaves = lm.leaves;

    IV snr0 = snr0_iv(), pi_c = pi_iv(), ln2_c = log2_iv();
    IV c06 = dec_06_iv(), c02 = dec_02_iv(), c08 = dec_08_iv(), c23 = dec_23_iv();
    std::vector<IV> gains(tr.k);
    for (int k = 0; k < tr.k; ++k)
        gains[k] = (tr.shadow_db[k] == 0.0) ? IV(1.0) : iv_exp(iv_mul(iv_div(IV(tr.shadow_db[k]), IV(10.0)), iv_log(IV(10.0))));

    for (int level : {11, 13, 16, 17}) {
        std::vector<double> lo_vec(tr.k, 0.0);
        uint64_t dl = 0;
        for (const auto& s : pieces) {
            double du_mid = 0.5 * (s.du.lo + s.du.hi);
            int depth = std::max(0, (int)std::ceil(level + std::log2(du_mid)));
            databound_iv(s.p, s.w, s.du, depth, tr, snr0, gains, pi_c, ln2_c, c06, c02, c08, c23, lo_vec, dl);
        }
        res.data_leaves += dl;
        bool pass = true;
        double min_m = INF;
        for (int k = 0; k < tr.k; ++k) {
            double mk = sub_dn(lo_vec[k], tr.demands[k]);
            min_m = std::min(min_m, mk);
            if (mk < 0.0) pass = false;
        }
        res.margin_data_mbit = min_m;
        if (pass) { res.data_strict_zero_tol = true; res.data_level_passed = level; break; }
    }

    res.all_strict_zero_tol = res.endpoints_exact && res.duration_strict && res.geom_strict_zero_tol && res.data_strict_zero_tol;
    res.all_contract_tol = res.endpoints_exact && (res.margin_duration_s >= -1e-8) && res.geom_contract_tol && res.data_strict_zero_tol;
    return res;
}

int main(int argc, char** argv) {
    std::fesetround(FE_UPWARD);
    assert(add_dn(1.0, 1e-16) == 1.0 && add_up(1.0, 1e-16) > 1.0);
    assert(mul_up(3.0, div_dn(1.0, 3.0)) <= 1.0 && mul_dn(3.0, div_up(1.0, 3.0)) >= 1.0);
    assert(mul_up(sqrt_dn(2.0), sqrt_dn(2.0)) <= 2.0 && mul_dn(sqrt_up(2.0), sqrt_up(2.0)) >= 2.0);
    std::cout << "Hardware FE_UPWARD self-test PASSED!\n";

    std::string in_path = argv[1], out_csv = argv[2];
    int nthreads = (argc > 3) ? std::stoi(argv[3]) : 64;
    std::ifstream in(in_path);
    std::string tok; int n_maps = 0; in >> tok >> n_maps; assert(tok == "MAPPINGS");
    std::map<std::pair<int,int>, MappingIV> maps;
    for (int im = 0; im < n_maps; ++im) {
        MappingIV mp; in >> tok >> mp.m >> mp.b >> mp.ns; assert(tok == "MAP");
        mp.du.resize(mp.ns); mp.G.resize(mp.ns); mp.W.resize(mp.ns);
        for (int s = 0; s < mp.ns; ++s) {
            in >> mp.du[s].lo >> mp.du[s].hi;
            for (int r = 0; r < 4; ++r) { mp.G[s][r].resize(mp.m); for (int j = 0; j < mp.m; ++j) in >> mp.G[s][r][j].lo >> mp.G[s][r][j].hi; }
            for (int r = 0; r < 3; ++r) { mp.W[s][r].resize(mp.b); for (int j = 0; j < mp.b; ++j) in >> mp.W[s][r][j].lo >> mp.W[s][r][j].hi; }
        }
        maps[{mp.m, mp.b}] = std::move(mp);
    }
    int n_traj = 0; in >> tok >> n_traj; assert(tok == "TRAJECTORIES");
    std::vector<TrajInput> trajs(n_traj);
    for (int it = 0; it < n_traj; ++it) {
        auto& tr = trajs[it];
        in >> tok >> tr.job_id >> tr.arm >> tr.k >> tr.q_mbit >> tr.seed >> tr.m >> tr.b >> tr.rep >> tr.tmax >> tr.np >> tr.nf;
        assert(tok == "TRAJ");
        tr.cp.resize(tr.m); for (int i = 0; i < tr.m; ++i) in >> tr.cp[i][0] >> tr.cp[i][1] >> tr.cp[i][2];
        tr.timing.resize(tr.b); for (int i = 0; i < tr.b; ++i) in >> tr.timing[i];
        tr.nodes.resize(tr.k); for (int i = 0; i < tr.k; ++i) in >> tr.nodes[i][0] >> tr.nodes[i][1] >> tr.nodes[i][2];
        tr.demands.resize(tr.k); for (int i = 0; i < tr.k; ++i) in >> tr.demands[i];
        tr.thresholds.resize(tr.k); for (int i = 0; i < tr.k; ++i) in >> tr.thresholds[i];
        tr.shifts.resize(tr.k); for (int i = 0; i < tr.k; ++i) in >> tr.shifts[i];
        tr.shadow_db.resize(tr.k); for (int i = 0; i < tr.k; ++i) in >> tr.shadow_db[i];
        tr.peaks.resize(tr.np); for (int i = 0; i < tr.np; ++i) for (int j = 0; j < 5; ++j) in >> tr.peaks[i][j];
        tr.nfz.resize(tr.nf); for (int i = 0; i < tr.nf; ++i) for (int j = 0; j < 3; ++j) in >> tr.nfz[i][j];
    }

    std::vector<AuditResult> results(n_traj);
    std::atomic<int> next_idx{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&]() {
            std::fesetround(FE_UPWARD);
            assert(add_dn(1.0, 1e-16) == 1.0 && add_up(1.0, 1e-16) > 1.0);
            while (true) {
                int i = next_idx.fetch_add(1);
                if (i >= n_traj) break;
                results[i] = audit_one(trajs[i], maps);
            }
        });
    }
    for (auto& th : pool) th.join();

    std::ofstream out(out_csv);
    out << std::setprecision(15);
    out << "job_id,arm,k,q_mbit,seed,m,representation,endpoints_exact,cp_box_exact,duration_strict,geom_strict_zero_tol,"
           "geom_contract_tol,data_strict_zero_tol,data_level_passed,all_strict_zero_tol,all_contract_tol,"
           "T_hi,margin_duration_s,margin_box_m,margin_clearance_m,margin_speed_m_s,margin_acc_m_s2,"
           "margin_data_mbit,min_clock_lo,max_geom_depth_used,geom_leaves,data_leaves\n";
    int n_strict = 0, n_contract = 0, n_geom_strict = 0, n_data_strict = 0;
    for (const auto& r : results) {
        if (r.all_strict_zero_tol) n_strict++;
        if (r.all_contract_tol) n_contract++;
        if (r.geom_strict_zero_tol) n_geom_strict++;
        if (r.data_strict_zero_tol) n_data_strict++;
        out << r.job_id << "," << r.arm << "," << r.k << "," << r.q_mbit << "," << r.seed << "," << r.m << "," << r.rep << ","
            << r.endpoints_exact << "," << r.cp_box_exact << "," << r.duration_strict << "," << r.geom_strict_zero_tol << ","
            << r.geom_contract_tol << "," << r.data_strict_zero_tol << "," << r.data_level_passed << ","
            << r.all_strict_zero_tol << "," << r.all_contract_tol << ","
            << r.T_hi << "," << r.margin_duration_s << "," << r.margin_box_m << "," << r.margin_clearance_m << ","
            << r.margin_speed_m_s << "," << r.margin_acc_m_s2 << "," << r.margin_data_mbit << ","
            << r.min_clock_lo << "," << r.max_geom_depth_used << "," << r.geom_leaves << "," << r.data_leaves << "\n";
    }
    std::cout << "=== STRICT OUTWARD-ROUNDED INTERVAL AUDIT (v2) ===\n";
    std::cout << "Total trajectories audited     : " << n_traj << "\n";
    std::cout << "Geom/kinematics strict (tol=0) : " << n_geom_strict << " / " << n_traj << "\n";
    std::cout << "Data strict (tol=0)            : " << n_data_strict << " / " << n_traj << "\n";
    std::cout << "ALL STRICT ZERO-TOL (tol=0)    : " << n_strict << " / " << n_traj << "\n";
    std::cout << "ALL CONTRACT TOL (tol=1e-8)    : " << n_contract << " / " << n_traj << "\n";
    return 0;
}
