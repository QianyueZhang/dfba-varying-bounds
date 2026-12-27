"""Bound sensitivity and cross-model control checks in Chapters 3 and 6."""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy.io as sio
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, linprog, minimize
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

PUB_CODE = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "local_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Generic row-scaled primal-dual solver (unscaled acceptance checks)
# ---------------------------------------------------------------------------
def pd_solve_generic(A_orig, b_orig, c, l, u, bio_idx, glc_idx, mu=1e-6, tol=1e-11, maxiter=120, warm=None):
    n = len(c)
    scale = 1.0 / np.maximum(np.asarray(np.abs(A_orig).max(axis=1).toarray()).ravel(), 1.0)
    A = (diags(scale) @ A_orig).tocsc()
    b = scale * b_orig

    if warm is None:
        r = linprog(
            -c, A_eq=A_orig, b_eq=b_orig, bounds=np.c_[l, u], method="highs",
            options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
        )
        if not r.success:
            raise RuntimeError(f"LP failed: {r.message}")
        margin = np.minimum(0.01, 0.1 * (u - l))
        x = np.clip(r.x, l + margin, u - margin)
        lam = -r.eqlin.marginals / scale
        zl = np.maximum(r.lower.marginals, 1e-3)
        zu = np.maximum(-r.upper.marginals, 1e-3)
    else:
        x, lam_unscaled, zl, zu = [a.copy() for a in warm]
        lam = lam_unscaled / scale
        margin = np.minimum(1e-10, 1e-3 * (u - l))
        x = np.clip(x, l + margin, u - margin)

    def residual_scaled(xv, lamv, zlv, zuv):
        sl = xv - l
        su = u - xv
        return -c + A.T @ lamv - zlv + zuv, A @ xv - b, sl * zlv - mu, su * zuv - mu

    def unscaled_norm(xv, lamv, zlv, zuv):
        sl = xv - l
        su = u - xv
        rd = -c + A.T @ lamv - zlv + zuv
        rp_orig = A_orig @ xv - b_orig
        rl = sl * zlv - mu
        ru = su * zuv - mu
        return float(max(np.max(np.abs(rd)), np.max(np.abs(rp_orig)), np.max(np.abs(rl)), np.max(np.abs(ru))))

    for it in range(maxiter):
        sl = x - l
        su = u - x
        rd, rp, rl, ru = residual_scaled(x, lam, zl, zu)
        norm = unscaled_norm(x, lam, zl, zu)
        if norm < tol:
            break
        D = zl / sl + zu / su
        K = bmat([[diags(D), A.T], [A, None]], format="csc")
        right = np.r_[-rd - rl / sl + ru / su, -rp]
        d = spsolve(K, right)
        dx = d[:n]
        dl = d[n:]
        dzl = (-rl - zl * dx) / sl
        dzu = (-ru + zu * dx) / su
        alpha = 1.0
        for vals, dvals in ((sl, dx), (su, -dx), (zl, dzl), (zu, dzu)):
            neg = dvals < 0
            if np.any(neg):
                alpha = min(alpha, 0.995 * np.min(-vals[neg] / dvals[neg]))
        old_merit = np.linalg.norm(np.r_[rd, rp, rl / max(mu, 1e-12), ru / max(mu, 1e-12)])
        for _ in range(38):
            new = [x + alpha * dx, lam + alpha * dl, zl + alpha * dzl, zu + alpha * dzu]
            rr = residual_scaled(*new)
            val = np.linalg.norm(np.r_[rr[0], rr[1], rr[2] / max(mu, 1e-12), rr[3] / max(mu, 1e-12)])
            if np.isfinite(val) and (val <= (1.0 - 1e-4 * alpha) * old_merit or unscaled_norm(*new) < tol):
                break
            alpha *= 0.5
        else:
            if norm <= max(tol, 1e-11):
                break
            raise RuntimeError(f"PD line search failed: residual={norm}")
        x, lam, zl, zu = new
    else:
        if norm > max(tol, 1e-11):
            raise RuntimeError(f"PD maxiter reached: residual={norm}")

    lam_orig = scale * lam
    sl = x - l
    su = u - x
    stat = float(np.max(np.abs(-c + A_orig.T @ lam_orig - mu / sl + mu / su)))
    D_barrier = mu / (sl ** 2) + mu / (su ** 2)
    info = {
        "equality_residual": float(np.max(np.abs(A_orig @ x - b_orig))),
        "stationarity_residual": stat,
        "primal_dual_residual": float(unscaled_norm(x, lam, zl, zu)),
        "complementarity_residual": float(max(np.max(np.abs(sl * zl - mu)), np.max(np.abs(su * zu - mu)))),
        "minimum_slack": float(min(np.min(sl), np.min(su))),
        "D_min": float(np.min(D_barrier)),
        "D_max": float(np.max(D_barrier)),
        "D_cond_diag": float(np.max(D_barrier) / np.min(D_barrier)),
        "newton_steps": int(it),
        "growth": float(x[bio_idx]),
        "glucose_flux": float(x[glc_idx]),
    }
    return x, lam_orig, zl, zu, info


# ---------------------------------------------------------------------------
# Model wrappers for SC (3,493 fluxes) and E. coli iJR904 (1,075 fluxes)
# ---------------------------------------------------------------------------
class SCControlModel:
    name = "SC"
    glc = 2664
    bio = 2984
    qmax = 12.9
    ks = 6.95

    def __init__(self, epsilon=1e-6):
        self.epsilon = epsilon
        p = PUB_CODE / "data/models/yeast_control/SC_Model.mat"
        raw_p = PUB_CODE / "data/models/yeast_control/SCerevisiae_Data.mat"
        m = sio.loadmat(p, simplify_cells=True)["Struct"]
        raw = next(v for k, v in sio.loadmat(raw_p, simplify_cells=True).items() if not k.startswith("__"))
        self.A = csc_matrix(m["A"])
        self.b = np.asarray(m["b"], float).ravel()
        self.c = np.asarray(m["c"], float).ravel()
        self.raw_lb = np.asarray(raw["lb"], float).ravel()
        self.raw_ub = np.asarray(raw["ub"], float).ravel()
        self.l_base = self.raw_lb - epsilon
        self.u_base = self.raw_ub + epsilon
        self.l_base[np.isneginf(self.l_base)] = -1000.0
        self.u_base[np.isposinf(self.u_base)] = 1000.0
        self.u_base[self.glc] = epsilon

    def bounds(self, S: float):
        s_pos = max(float(S), 0.0)
        l = self.l_base.copy()
        u = self.u_base.copy()
        l[self.glc] = -self.qmax * s_pos / (self.ks + s_pos) - self.epsilon
        return l, u

    def dl_dS(self, S: float):
        s_pos = max(float(S), 0.0)
        dl = np.zeros(len(self.c))
        dl[self.glc] = -self.qmax * self.ks / ((self.ks + s_pos) ** 2)
        return dl


class EColiIJR904Model:
    """E. coli K-12 iJR904 genome-scale model with Chapter 4.1.3 glucose/O2 kinetics
    and Chapter 6.2.1 zero non-growth ATP-maintenance lower bound (growth-associated
    45.56 mmol ATP gDW^-1 retained in BiomassEcoli).
    """
    name = "EC_iJR904"
    bio = 268
    glc = 397
    xyl = 741
    o2 = 499
    atpm = 211
    qmax = 10.0
    ks = 1.0
    o2_cap = 20.0 / 1.1  # 18.181818... mmol gDW^-1 h^-1 (Section 4.1.3)

    def __init__(self, epsilon=1e-6, zero_ngam=True):
        self.epsilon = epsilon
        self.zero_ngam = zero_ngam
        raw_p = PUB_CODE / "data/models/diauxic/iJR904.mat"
        proc_p = PUB_CODE / "data/models/diauxic/E-coli_Model.mat"
        self.raw = sio.loadmat(raw_p, simplify_cells=True)["iJR904"]
        proc = sio.loadmat(proc_p, simplify_cells=True)["Struct"]
        self.A = csc_matrix(proc["A"])
        self.b = np.asarray(proc["b"], float).ravel()
        self.c = np.asarray(proc["c"], float).ravel()
        self.raw_lb = np.asarray(self.raw["lb"], float).ravel()
        self.raw_ub = np.asarray(self.raw["ub"], float).ravel()

        lb_use = np.maximum(self.raw_lb, -1000.0).copy()
        ub_use = np.minimum(self.raw_ub, 1000.0).copy()
        if zero_ngam:
            # Match Chapter 6.2.1 convention (no positive non-growth ATP-maintenance lower bound)
            lb_use[self.atpm] = 0.0
            ub_use[self.atpm] = 1000.0

        self.l_base = lb_use - epsilon
        self.u_base = ub_use + epsilon
        # Single-substrate glucose medium: xylose absent
        self.l_base[self.xyl] = -epsilon
        self.u_base[self.xyl] = epsilon
        self.l_base[self.o2] = -self.o2_cap - epsilon
        self.u_base[self.o2] = epsilon
        self.u_base[self.glc] = epsilon
        self.provenance = {
            "raw_mat_sha256": sha256(raw_p),
            "processed_mat_sha256": sha256(proc_p),
            "shape": list(self.A.shape),
            "raw_shape": list(self.raw["S"].shape),
            "zero_ngam_matching_sec_6_2_1": zero_ngam,
        }

    def bounds(self, S: float):
        s_pos = max(float(S), 0.0)
        l = self.l_base.copy()
        u = self.u_base.copy()
        l[self.glc] = -self.qmax * s_pos / (self.ks + s_pos) - self.epsilon
        return l, u


# ---------------------------------------------------------------------------
# Diagnostic 1: Chapter 3 genome-scale moving-bound sensitivity & bound census
# ---------------------------------------------------------------------------
def run_diagnostic_1_ch3():
    print("=== Diagnostic 1: Genome-scale moving-bound sensitivity & conditioning ===", flush=True)
    sc = SCControlModel(epsilon=1e-6)
    lb, ub = sc.raw_lb, sc.raw_ub
    fixed_zero = int(np.sum((lb == 0.0) & (ub == 0.0)))
    fixed_any = int(np.sum(lb == ub))
    irrev_zero_lb = int(np.sum((lb == 0.0) & (ub > 0.0)))
    unbounded_both = int(np.sum(np.isneginf(lb) & np.isposinf(ub)))

    sens_checks = []
    mu = 1e-6
    h = 1e-5
    for S_val in (0.5, 2.0, 20.0):
        l0, u0 = sc.bounds(S_val)
        x0, lam0, zl0, zu0, info0 = pd_solve_generic(sc.A, sc.b, sc.c, l0, u0, sc.bio, sc.glc, mu=mu, tol=3e-13)
        sl = x0 - l0
        su = u0 - x0
        D = mu / (sl ** 2) + mu / (su ** 2)
        rhs_top = (mu / (sl ** 2)) * sc.dl_dS(S_val)
        t0 = time.perf_counter()
        K = bmat([[diags(D), sc.A.T], [sc.A, None]], format="csc")
        sol_sens = spsolve(K, np.r_[rhs_top, np.zeros(len(sc.b))])
        sens_ms = (time.perf_counter() - t0) * 1000.0
        dv_dS = sol_sens[: len(sc.c)]

        lm, um = sc.bounds(S_val - h)
        xm, *_ = pd_solve_generic(sc.A, sc.b, sc.c, lm, um, sc.bio, sc.glc, mu=mu, tol=3e-13, warm=(x0, lam0, zl0, zu0))
        lp_b, up_b = sc.bounds(S_val + h)
        xp, *_ = pd_solve_generic(sc.A, sc.b, sc.c, lp_b, up_b, sc.bio, sc.glc, mu=mu, tol=3e-13, warm=(x0, lam0, zl0, zu0))
        fd_dv_dS = (xp - xm) / (2.0 * h)

        sens_checks.append({
            "S_g_L": S_val,
            "dg_dS_eq336": float(dv_dS[sc.bio]),
            "dg_dS_central_fd": float(fd_dv_dS[sc.bio]),
            "dg_dS_abs_diff": float(abs(dv_dS[sc.bio] - fd_dv_dS[sc.bio])),
            "dvG_dS_eq336": float(dv_dS[sc.glc]),
            "dvG_dS_central_fd": float(fd_dv_dS[sc.glc]),
            "dvG_dS_abs_diff": float(abs(dv_dS[sc.glc] - fd_dv_dS[sc.glc])),
            "max_all_flux_sens_diff": float(np.max(np.abs(dv_dS - fd_dv_dS))),
            "linear_solve_ms": float(sens_ms),
            "D_min": info0["D_min"],
            "D_max": info0["D_max"],
            "D_cond_diag": info0["D_cond_diag"],
            "minimum_slack": info0["minimum_slack"],
        })
        print(
            f"  S={S_val}: dg/dS diff={sens_checks[-1]['dg_dS_abs_diff']:.2e}, "
            f"dvG/dS diff={sens_checks[-1]['dvG_dS_abs_diff']:.2e}, "
            f"D_cond={info0['D_cond_diag']:.2e}, time={sens_ms:.2f} ms",
            flush=True,
        )

    print(
        f"  SC bound census: total={len(lb)}, fixed_zero={fixed_zero}, fixed_any={fixed_any}, "
        f"irrev_lb0={irrev_zero_lb}, unbounded_both={unbounded_both}",
        flush=True,
    )
    return {
        "sc_bound_census": {
            "total_fluxes": int(len(lb)),
            "equality_rows": int(sc.A.shape[0]),
            "fixed_zero_bounds_lb_eq_ub_eq_0": fixed_zero,
            "fixed_any_bounds_lb_eq_ub": fixed_any,
            "irreversible_zero_lb_pos_ub": irrev_zero_lb,
            "unbounded_both_sides": unbounded_both,
        },
        "eq336_parametric_sensitivity_checks": sens_checks,
    }


class BudgetEnd(Exception):
    pass


class Evaluator:
    def __init__(self, fun, budget):
        self.fun = fun
        self.budget = budget
        self.n = 0
        self.best = np.inf
        self.u = None
        self.trace = []

    def __call__(self, u):
        if self.n >= self.budget:
            raise BudgetEnd()
        val = float(self.fun(np.asarray(u, float)))
        self.n += 1
        if val < self.best:
            self.best = val
            self.u = np.array(u, float).copy()
        self.trace.append(self.best)
        return val


def swarm(e: Evaluator, seed: int, secant: bool = False):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(0.0, 0.2, (20, 7))
    v = rng.uniform(-0.03, 0.03, (20, 7))
    fit = np.array([e(x) for x in pop])
    pb = pop.copy()
    pf = fit.copy()
    g = pop[np.argmin(fit)].copy()
    gf = float(np.min(fit))
    try:
        while True:
            for j in range(20):
                old = pop[j].copy()
                vold = v[j].copy()
                fold = fit[j]
                v[j] = np.clip(
                    0.8 * v[j] + 1.49445 * rng.random() * (pb[j] - pop[j]) + 1.49445 * rng.random() * (g - pop[j]),
                    -0.03, 0.03,
                )
                pop[j] = np.clip(pop[j] + v[j], 0.0, 0.2)
                fit[j] = e(pop[j])
                if secant:
                    den = old - pop[j]
                    td = np.divide(fold - fit[j], den, out=np.zeros(7), where=np.abs(den) > 1e-14)
                    v[j] = np.clip(
                        0.8 * vold + 1.49445 * rng.random() * (pb[j] - old) + 1.49445 * rng.random() * (g - old)
                        - 1.49445 * 0.8 * rng.random() * td,
                        -0.03, 0.03,
                    )
                    pop[j] = np.clip(pop[j] + v[j], 0.0, 0.2)
                    fit[j] = e(pop[j])
                if fit[j] < pf[j]:
                    pf[j] = fit[j]
                    pb[j] = pop[j].copy()
                if fit[j] < gf:
                    gf = float(fit[j])
                    g = pop[j].copy()
    except BudgetEnd:
        pass
    return e.u


def build_ecoli_pchip_table(ec: EColiIJR904Model, mu=1e-6, refine_tol=2e-5):
    t_start = time.perf_counter()
    grid = np.unique(np.r_[0.0, np.geomspace(1e-5, 1.0, 25), np.linspace(1.0, 20.0, 25), np.linspace(20.0, 100.0, 17)])
    rows = []
    warm = None
    for S in grid[::-1]:
        l, u = ec.bounds(float(S))
        try:
            x, lam, zl, zu, d = pd_solve_generic(ec.A, ec.b, ec.c, l, u, ec.bio, ec.glc, mu=mu, tol=1e-11, warm=warm)
        except RuntimeError:
            x, lam, zl, zu, d = pd_solve_generic(ec.A, ec.b, ec.c, l, u, ec.bio, ec.glc, mu=mu, tol=1e-11, warm=None)
        warm = (x, lam, zl, zu)
        rows.append({"S": float(S), **d})
    rows.sort(key=lambda r: r["S"])

    intervals = list(zip([r["S"] for r in rows[:-1]], [r["S"] for r in rows[1:]]))
    for _ in range(7):
        rows.sort(key=lambda r: r["S"])
        s_arr = np.array([r["S"] for r in rows])
        v_arr = np.array([[r["growth"], r["glucose_flux"]] for r in rows])
        fit = PchipInterpolator(s_arr, v_arr, axis=0)
        add = []
        next_intervals = []
        for a, b_end in intervals:
            S_mid = 0.5 * (a + b_end)
            l, u = ec.bounds(float(S_mid))
            try:
                x, lam, zl, zu, d = pd_solve_generic(ec.A, ec.b, ec.c, l, u, ec.bio, ec.glc, mu=mu, tol=1e-11, warm=warm)
            except RuntimeError:
                x, lam, zl, zu, d = pd_solve_generic(ec.A, ec.b, ec.c, l, u, ec.bio, ec.glc, mu=mu, tol=1e-11, warm=None)
            warm = (x, lam, zl, zu)
            actual = np.array([d["growth"], d["glucose_flux"]])
            err = float(np.max(np.abs(actual - fit(S_mid))))
            if err > refine_tol:
                add.append({"S": float(S_mid), **d})
                next_intervals.extend([(a, S_mid), (S_mid, b_end)])
        rows.extend(add)
        intervals = next_intervals
        if not add:
            break
    rows.sort(key=lambda r: r["S"])
    return rows, time.perf_counter() - t_start


class TwoSpeciesTableReactor:
    def __init__(self, sc_rows, sp2_rows, boundary_ramp=1e-5):
        self.boundary_ramp = boundary_ramp
        self.curves = [
            PchipInterpolator([r["S"] for r in sc_rows], [[r["growth"], r["glucose_flux"]] for r in sc_rows], axis=0),
            PchipInterpolator([r["S"] for r in sp2_rows], [[r["growth"], r["glucose_flux"]] for r in sp2_rows], axis=0),
        ]

    def simulate(self, u, rtol=1e-7, atol=1e-9, initial=None, horizon=14.0):
        y = np.array([0.5, 0.001, 0.001, 20.0], float) if initial is None else np.array(initial, float)
        minimum_s = float(y[3])
        for j, feed in enumerate(u):
            def rhs(t, yy):
                V, x1, x2, S = yy
                Suse = max(S, 0.0)
                a, b = (c(Suse) for c in self.curves)
                factor = min(1.0, Suse / self.boundary_ramp)
                a = a * factor
                b = b * factor
                return [feed, (a[0] - feed / V) * x1, (b[0] - feed / V) * x2, feed / V * (100.0 - S) + 0.18 * (a[1] * x1 + b[1] * x2)]

            span = (j * horizon / len(u), (j + 1) * horizon / len(u))
            sol = solve_ivp(rhs, span, y, rtol=rtol, atol=atol, method="DOP853", max_step=0.25)
            if not sol.success:
                raise RuntimeError(sol.message)
            y = sol.y[:, -1]
            minimum_s = min(minimum_s, float(np.min(sol.y[3])))
        J = float((1.0 - y[1] / y[2]) ** 2)
        return {"objective": J, "terminal": y.tolist(), "minimum_glucose": minimum_s}


def direct_kkt_verify_policy(sc_mod: SCControlModel, sp2_mod, u, mu=1e-6, rtol=5e-8, atol=5e-11):
    """Integrate amount-form reactor balances solving both genome-scale primal-dual KKT systems directly at every RHS."""
    t0 = time.perf_counter()
    V0 = 0.5
    m_state = np.array([V0 * 0.001, V0 * 0.001, V0 * 20.0], float)
    warm = [None, None]
    stats = {
        "rhs_calls": 0,
        "max_equality_residual": 0.0,
        "max_complementarity_residual": 0.0,
        "max_primal_dual_residual": 0.0,
        "minimum_slack": math.inf,
        "minimum_glucose_g_L": 20.0,
    }
    dt = 2.0
    for j, feed in enumerate(u):
        V_start = V0 + sum(u[:j]) * dt
        t_start = j * dt

        def rhs(t, m):
            stats["rhs_calls"] += 1
            V = V_start + feed * (t - t_start)
            S = m[2] / V
            Suse = max(S, 0.0)
            stats["minimum_glucose_g_L"] = min(stats["minimum_glucose_g_L"], float(S))
            factor = min(1.0, Suse / 1e-5)
            rates = []
            for idx, mod in enumerate((sc_mod, sp2_mod)):
                l, ub = mod.bounds(Suse)
                try:
                    x, lam, zl, zu, d = pd_solve_generic(mod.A, mod.b, mod.c, l, ub, mod.bio, mod.glc, mu=mu, tol=1e-11, warm=warm[idx])
                except RuntimeError:
                    x, lam, zl, zu, d = pd_solve_generic(mod.A, mod.b, mod.c, l, ub, mod.bio, mod.glc, mu=mu, tol=1e-11, warm=None)
                warm[idx] = (x, lam, zl, zu)
                stats["max_equality_residual"] = max(stats["max_equality_residual"], d["equality_residual"])
                stats["max_complementarity_residual"] = max(stats["max_complementarity_residual"], d["complementarity_residual"])
                stats["max_primal_dual_residual"] = max(stats["max_primal_dual_residual"], d["primal_dual_residual"])
                stats["minimum_slack"] = min(stats["minimum_slack"], d["minimum_slack"])
                rates.append((d["growth"] * factor, d["glucose_flux"] * factor))
            (g1, v1), (g2, v2) = rates
            return [g1 * m[0], g2 * m[1], feed * 100.0 + 0.18 * (v1 * m[0] + v2 * m[1])]

        sol = solve_ivp(rhs, (t_start, t_start + dt), m_state, method="DOP853", rtol=rtol, atol=atol, max_step=0.25)
        if not sol.success:
            raise RuntimeError(sol.message)
        m_state = sol.y[:, -1]

    Vf = V0 + dt * float(np.sum(u))
    x1_f = float(m_state[0] / Vf)
    x2_f = float(m_state[1] / Vf)
    S_f = float(m_state[2] / Vf)
    ratio = x1_f / x2_f
    J = float((1.0 - ratio) ** 2)
    elapsed = time.perf_counter() - t0
    return {
        "terminal_volume_L": Vf,
        "terminal_X1_gDW_L": x1_f,
        "terminal_X2_gDW_L": x2_f,
        "terminal_S_g_L": S_f,
        "objective_J": J,
        "abs_ratio_error": abs(1.0 - ratio),
        "abs_ratio_error_percent": 100.0 * abs(1.0 - ratio),
        "elapsed_seconds": elapsed,
        **stats,
    }


def run_diagnostic_3_energy_consistent_coculture():
    print("=== Diagnostic 3: Energy-consistent S. cerevisiae + E. coli iJR904 co-culture control ===", flush=True)
    ec = EColiIJR904Model(epsilon=1e-6, zero_ngam=True)
    sc = SCControlModel(epsilon=1e-6)

    # 3A. Closed-exchange ATP dissipation test on unexpanded iJR904 (Fritzemeier et al. [19])
    rxns = [str(r) for r in ec.raw["rxns"]]
    lb_closed = np.maximum(ec.raw_lb.copy(), -1000.0)
    ub_closed = np.minimum(ec.raw_ub.copy(), 1000.0)
    ex_indices = [i for i, r in enumerate(rxns) if r.startswith("EX_")]
    for i in ex_indices:
        lb_closed[i] = 0.0
        ub_closed[i] = 0.0
    lb_closed[ec.atpm] = 0.0
    ub_closed[ec.atpm] = 1000.0
    c_atpm = np.zeros(len(rxns))
    c_atpm[ec.atpm] = -1.0
    res_egc_proc = linprog(c_atpm, A_eq=ec.A, b_eq=ec.b, bounds=np.c_[lb_closed, ub_closed], method="highs")
    res_egc_raw = linprog(c_atpm, A_eq=csc_matrix(ec.raw["S"]), b_eq=np.zeros(ec.raw["S"].shape[0]), bounds=np.c_[lb_closed, ub_closed], method="highs")
    max_closed_atp_proc = float(-res_egc_proc.fun)
    max_closed_atp_raw = float(-res_egc_raw.fun)

    # Unexpanded LP growth & yield at S = 20 g/L (both zero_ngam matching Sec 6.2.1 and source ATPM=7.6)
    def unexp_ec_at_20(ngam_lb: float):
        lb_20 = np.maximum(ec.raw_lb.copy(), -1000.0)
        ub_20 = np.minimum(ec.raw_ub.copy(), 1000.0)
        lb_20[ec.atpm] = ngam_lb
        ub_20[ec.atpm] = 1000.0 if ngam_lb == 0.0 else 7.6
        lb_20[ec.xyl] = 0.0
        ub_20[ec.xyl] = 0.0
        lb_20[ec.o2] = -ec.o2_cap
        ub_20[ec.o2] = 0.0
        lb_20[ec.glc] = -ec.qmax * 20.0 / (ec.ks + 20.0)
        ub_20[ec.glc] = 0.0
        r20 = linprog(-ec.c, A_eq=ec.A, b_eq=ec.b, bounds=np.c_[lb_20, ub_20], method="highs")
        g20 = float(-r20.fun)
        vg20 = float(r20.x[ec.glc])
        return {"growth_h_inv": g20, "glucose_flux_mmol_gDW_h": vg20, "apparent_yield_gDW_g": float(g20 / (0.18 * abs(vg20)))}

    ec_s20_zero_ngam = unexp_ec_at_20(0.0)
    ec_s20_atpm76 = unexp_ec_at_20(7.6)
    print(
        f"  iJR904 closed-exchange ATP: raw={max_closed_atp_raw}, proc={max_closed_atp_proc}; "
        f"S=20 (zero-NGAM): g={ec_s20_zero_ngam['growth_h_inv']:.4f} h^-1, yield={ec_s20_zero_ngam['apparent_yield_gDW_g']:.4f} gDW/g; "
        f"(ATPM=7.6): g={ec_s20_atpm76['growth_h_inv']:.4f} h^-1, yield={ec_s20_atpm76['apparent_yield_gDW_g']:.4f} gDW/g",
        flush=True,
    )

    # 3B. Build iJR904 response table & pair with SC response table
    sc_table_raw = json.loads((PUB_CODE / "experiments/adaptive_feedback/data/flux_table_eps1e-06.json").read_text())
    sc_rows = sc_table_raw["SC"]["rows"]
    ec_rows, ec_table_sec = build_ecoli_pchip_table(ec, mu=1e-6, refine_tol=2e-5)
    print(f"  Built iJR904 PCHIP table: {len(ec_rows)} nodes in {ec_table_sec:.2f} s", flush=True)

    reactor = TwoSpeciesTableReactor(sc_rows, ec_rows)
    s_cross = float(brentq(lambda s: float(reactor.curves[0](s)[0] - reactor.curves[1](s)[0]), 0.5, 50.0))
    g_cross = float(reactor.curves[0](s_cross)[0])
    print(f"  Specific growth crossover: S_cross = {s_cross:.3f} g/L (g = {g_cross:.4f} h^-1)", flush=True)

    t_pchip0 = time.perf_counter()
    for _ in range(20):
        reactor.simulate(np.ones(7) * 0.1)
    pchip_ms = (time.perf_counter() - t_pchip0) / 20.0 * 1000.0

    baselines = {}
    for label, u_vec in [
        ("no_feed", np.zeros(7)),
        ("constant_0.1", np.ones(7) * 0.1),
        ("constant_0.2", np.ones(7) * 0.2),
        ("late_feed", np.r_[np.zeros(4), np.ones(3) * 0.2]),
    ]:
        baselines[label] = reactor.simulate(u_vec)

    # 3C. Direct feed optimisation: SLSQP vs PSO vs Secant-PSO (seeds 1701-1705, budget 400)
    seeds = [1701, 1702, 1703, 1704, 1705]
    budget = 400
    opt_runs = []
    for method in ("SLSQP", "PSO", "Secant-PSO"):
        for seed in seeds:
            e = Evaluator(lambda u: reactor.simulate(u)["objective"], budget)
            t0 = time.perf_counter()
            if method == "SLSQP":
                x0 = np.random.default_rng(seed).uniform(0.0, 0.2, 7)
                try:
                    minimize(e, x0, method="SLSQP", bounds=[(0.0, 0.2)] * 7, options={"maxiter": 400, "ftol": 1e-10, "eps": 1e-5})
                except BudgetEnd:
                    pass
            else:
                swarm(e, seed, secant=(method == "Secant-PSO"))
            elapsed = time.perf_counter() - t0
            tight = reactor.simulate(e.u, rtol=1e-9, atol=1e-11)
            evals_1e4 = next((i + 1 for i, v in enumerate(e.trace) if v <= 1e-4), None)
            evals_1e6 = next((i + 1 for i, v in enumerate(e.trace) if v <= 1e-6), None)
            opt_runs.append({
                "method": method,
                "seed": seed,
                "evaluations": e.n,
                "seconds": elapsed,
                "objective": e.best,
                "tight_objective": tight["objective"],
                "tight_terminal": tight["terminal"],
                "minimum_glucose": tight["minimum_glucose"],
                "evals_to_1e-4": evals_1e4,
                "evals_to_1e-6": evals_1e6,
                "control": e.u.tolist(),
            })

    method_summary = {}
    for method in ("SLSQP", "PSO", "Secant-PSO"):
        sub = [r for r in opt_runs if r["method"] == method]
        e4 = [r["evals_to_1e-4"] for r in sub if r["evals_to_1e-4"] is not None]
        e6 = [r["evals_to_1e-6"] for r in sub if r["evals_to_1e-6"] is not None]
        method_summary[method] = {
            "median_objective": float(np.median([r["objective"] for r in sub])),
            "min_objective": float(np.min([r["objective"] for r in sub])),
            "max_objective": float(np.max([r["objective"] for r in sub])),
            "median_evaluations": float(np.median([r["evaluations"] for r in sub])),
            "median_seconds": float(np.median([r["seconds"] for r in sub])),
            "reached_1e-4_count": len(e4),
            "median_evals_to_1e-4": float(np.median(e4)) if e4 else None,
            "range_evals_to_1e-4": [min(e4), max(e4)] if e4 else None,
            "reached_1e-6_count": len(e6),
            "median_evals_to_1e-6": float(np.median(e6)) if e6 else None,
            "range_evals_to_1e-6": [min(e6), max(e6)] if e6 else None,
        }
        print(
            f"  {method}: med J={method_summary[method]['median_objective']:.2e}, "
            f"med evals={method_summary[method]['median_evaluations']}, "
            f"med 1e-4={method_summary[method]['median_evals_to_1e-4']}, "
            f"med 1e-6={method_summary[method]['median_evals_to_1e-6']}, "
            f"med sec={method_summary[method]['median_seconds']:.2f}s",
            flush=True,
        )

    best_slsqp = min([r for r in opt_runs if r["method"] == "SLSQP"], key=lambda r: r["objective"])
    print("  Running direct 4,568-flux KKT trajectory verification on best SLSQP policy...", flush=True)
    direct_slsqp_check = direct_kkt_verify_policy(sc, ec, best_slsqp["control"])
    print(
        f"  Direct KKT check (best SLSQP): X_SC={direct_slsqp_check['terminal_X1_gDW_L']:.4f}, "
        f"X_EC={direct_slsqp_check['terminal_X2_gDW_L']:.4f}, "
        f"ratio_err={direct_slsqp_check['abs_ratio_error_percent']:.5f}%, "
        f"direct_sec={direct_slsqp_check['elapsed_seconds']:.2f}s vs PCHIP {pchip_ms:.2f}ms",
        flush=True,
    )

    # 3D. 7-15-1 Neural Surrogate + SLSQP mechanistic correction (exact Section 6.6 protocol)
    print("  Training 7-15-1 neural surrogate on 1,000 LHS trajectories...", flush=True)
    t_prep0 = time.perf_counter()
    lhs_inputs = 0.2 * qmc.LatinHypercube(7, seed=731).random(1000)
    z_targets = np.array([
        math.log(r["terminal"][1] / r["terminal"][2])
        for r in (reactor.simulate(u) for u in lhs_inputs)
    ])
    order = np.random.default_rng(732).permutation(1000)
    tr_idx, va_idx, te_idx = order[:700], order[700:850], order[850:]
    candidates = []
    for s_nn in (733, 734, 735):
        net = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(15,), activation="logistic", solver="lbfgs", alpha=1e-4, max_iter=1500, tol=1e-7, random_state=s_nn),
        )
        net.fit(lhs_inputs[tr_idx], z_targets[tr_idx])
        val_rmse = float(np.sqrt(mean_squared_error(z_targets[va_idx], net.predict(lhs_inputs[va_idx]))))
        candidates.append((val_rmse, s_nn, net))
    prep_seconds = time.perf_counter() - t_prep0
    val_rmse, best_nn_seed, net = min(candidates, key=lambda x: x[0])
    te_pred = net.predict(lhs_inputs[te_idx])
    te_log_rmse = float(np.sqrt(mean_squared_error(z_targets[te_idx], te_pred)))
    te_log_r2 = float(r2_score(z_targets[te_idx], te_pred))

    audit_inputs = 0.2 * qmc.LatinHypercube(7, seed=2731).random(200)
    audit_z = np.array([math.log(r["terminal"][1] / r["terminal"][2]) for r in (reactor.simulate(u) for u in audit_inputs)])
    audit_pred = net.predict(audit_inputs)
    audit_rmse = float(np.sqrt(mean_squared_error(audit_z, audit_pred)))
    audit_r2 = float(r2_score(audit_z, audit_pred))

    corr_runs = []
    for p_seed in range(736, 741):
        e_nn = Evaluator(lambda u: float(np.expm1(net.predict(np.asarray(u).reshape(1, -1))[0]) ** 2), 1000)
        t_nn0 = time.perf_counter()
        u_prop = swarm(e_nn, p_seed, secant=False)
        nn_search_sec = time.perf_counter() - t_nn0
        before_mech = reactor.simulate(u_prop, rtol=1e-9, atol=1e-11)

        e_corr = Evaluator(lambda u: reactor.simulate(u, rtol=1e-9, atol=1e-11)["objective"], 400)
        t_c0 = time.perf_counter()
        try:
            minimize(e_corr, u_prop, method="SLSQP", bounds=[(0.0, 0.2)] * 7, options={"maxiter": 400, "ftol": 1e-12, "eps": 1e-5})
        except BudgetEnd:
            pass
        corr_sec = time.perf_counter() - t_c0
        after_mech = reactor.simulate(e_corr.u, rtol=1e-10, atol=1e-12)
        corr_runs.append({
            "seed": p_seed,
            "nn_search_seconds": nn_search_sec,
            "before_J": before_mech["objective"],
            "before_ratio_err_pct": 100.0 * abs(1.0 - before_mech["terminal"][1] / before_mech["terminal"][2]),
            "correction_evaluations": e_corr.n,
            "correction_seconds": corr_sec,
            "after_J": after_mech["objective"],
            "after_ratio_err_pct": 100.0 * abs(1.0 - after_mech["terminal"][1] / after_mech["terminal"][2]),
            "proposed_control": np.asarray(u_prop).tolist(),
            "corrected_control": e_corr.u.tolist(),
        })
    direct_seed736_check = direct_kkt_verify_policy(sc, ec, corr_runs[0]["corrected_control"])
    print(
        f"  Surrogate (700 train): prep={prep_seconds:.2f}s, test_RMSE={te_log_rmse:.5f}, "
        f"audit_RMSE={audit_rmse:.5f}, audit_R2={audit_r2:.5f}, "
        f"seed736 before={corr_runs[0]['before_ratio_err_pct']:.3f}% -> after direct KKT={direct_seed736_check['abs_ratio_error_percent']:.5f}%",
        flush=True,
    )

    return {
        "ecoli_ijr904_provenance": ec.provenance,
        "closed_exchange_atp_test": {
            "exchange_reactions_closed": len(ex_indices),
            "max_atpm_raw_mmol_gDW_h": max_closed_atp_raw,
            "max_atpm_processed_mmol_gDW_h": max_closed_atp_proc,
            "S20_zero_ngam": ec_s20_zero_ngam,
            "S20_source_atpm_7_6": ec_s20_atpm76,
        },
        "ecoli_pchip_rows": ec_rows,
        "ecoli_pchip_table": {
            "node_count": len(ec_rows),
            "build_seconds": ec_table_sec,
            "sc_node_count": len(sc_rows),
            "growth_crossover_S_g_L": s_cross,
            "growth_at_crossover_h_inv": g_cross,
            "single_pchip_rollout_ms": pchip_ms,
            "single_direct_kkt_rollout_s": direct_slsqp_check["elapsed_seconds"],
            "table_speedup_factor": direct_slsqp_check["elapsed_seconds"] / (pchip_ms / 1000.0),
        },
        "baselines": baselines,
        "optimiser_runs": opt_runs,
        "optimiser_summary": method_summary,
        "best_slsqp": best_slsqp,
        "best_slsqp_direct_kkt": direct_slsqp_check,
        "neural_surrogate": {
            "prep_seconds": prep_seconds,
            "selected_seed": best_nn_seed,
            "validation_log_ratio_rmse": val_rmse,
            "test_log_ratio_rmse": te_log_rmse,
            "test_log_ratio_r2": te_log_r2,
            "audit200_log_ratio_rmse": audit_rmse,
            "audit200_log_ratio_r2": audit_r2,
            "correction_runs": corr_runs,
            "median_correction_evaluations": float(np.median([r["correction_evaluations"] for r in corr_runs])),
            "range_correction_evaluations": [min(r["correction_evaluations"] for r in corr_runs), max(r["correction_evaluations"] for r in corr_runs)],
            "before_J_range": [min(r["before_J"] for r in corr_runs), max(r["before_J"] for r in corr_runs)],
            "after_J_range": [min(r["after_J"] for r in corr_runs), max(r["after_J"] for r in corr_runs)],
            "seed736_direct_kkt": direct_seed736_check,
        },
    }
