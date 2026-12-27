"""Supplementary numerical checks for Chapters 3, 4 and 6 and Appendix B."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import scipy.io as sio
from scipy import optimize
from scipy.integrate import solve_ivp
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import spsolve
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT_DIR = HERE / "local_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_mlp_stopping() -> list[dict]:
    """Compare 1,500-iteration and 10,000-iteration L-BFGS fits for Section 6.7.2."""
    ref_data = ROOT / "experiments/constrained_control/reference/data"
    with np.load(ref_data / "training.npz") as train:
        x_tr, y_tr = train["X"].copy(), train["Y"].copy()
    with np.load(ref_data / "validation.npz") as val:
        x_va, y_va = val["X"].copy(), val["Y"].copy()
    with np.load(ref_data / "test.npz") as test:
        x_te, y_te = test["X"].copy(), test["Y"].copy()

    xs = StandardScaler().fit(x_tr)
    ys = StandardScaler().fit(y_tr)
    xt, yt = xs.transform(x_tr), ys.transform(y_tr)
    xv, yv = xs.transform(x_va), ys.transform(y_va)
    xte = xs.transform(x_te)

    orig_minimize = optimize.minimize
    rows = []
    for max_it in (1500, 10000):
        for seed in (733, 734, 735):
            captured: dict = {}

            def inspect_minimize(*args, **kwargs):
                res = orig_minimize(*args, **kwargs)
                captured["nit"] = int(res.nit)
                captured["fun"] = float(res.fun)
                captured["max_abs_grad"] = float(np.max(np.abs(res.jac)))
                msg = res.message
                if isinstance(msg, bytes):
                    msg = msg.decode("utf-8", errors="replace")
                captured["message"] = str(msg)
                return res

            model = MLPRegressor(
                hidden_layer_sizes=(15,),
                activation="logistic",
                solver="lbfgs",
                alpha=1e-4,
                max_iter=max_it,
                tol=1e-7,
                random_state=seed,
            )
            t0 = time.perf_counter()
            with patch.object(optimize, "minimize", inspect_minimize):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(xt, yt)
            dt = time.perf_counter() - t0
            val_std_mse = float(np.mean((model.predict(xv) - yv) ** 2))
            pred_te = ys.inverse_transform(model.predict(xte))
            res_te = pred_te - y_te
            rows.append({
                "max_iter": max_it,
                "seed": seed,
                "n_iter": int(model.n_iter_),
                "converged_without_warning": len(caught) == 0,
                "lbfgs_message": captured["message"],
                "max_abs_grad": captured["max_abs_grad"],
                "train_loss": float(model.loss_),
                "val_joint_std_mse": val_std_mse,
                "test_log_ratio_rmse": float(np.sqrt(np.mean(res_te[:, 0] ** 2))),
                "test_log_biomass_rmse": float(np.sqrt(np.mean(res_te[:, 1] ** 2))),
                "test_biomass_rmse_gDW": float(
                    np.sqrt(np.mean((np.exp(pred_te[:, 1]) - np.exp(y_te[:, 1])) ** 2))
                ),
                "fit_seconds": dt,
            })
    return rows


def run_depleted_survey() -> dict:
    """Identify constrained policies entering the S < 1e-5 g/L rate-arrest band."""
    pol_dir = ROOT / "experiments/constrained_control/reference/results/policies"
    scripts_dir = str(ROOT / "experiments/constrained_control/scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from simulator import Reactor  # noqa: E402

    reactor = Reactor()
    depleted = []
    for pfile in sorted(pol_dir.glob("*.json")):
        rec = json.loads(pfile.read_text(encoding="utf-8"))
        if rec["controls"] is None:
            continue
        u = np.asarray(rec["controls"], float)
        init = np.asarray(rec["initial"], float)
        amounts = init[0] * init[1:]
        rhs_calls = 0
        min_s_stage = float(init[3])
        min_s_accepted = float(init[3])
        time_in_ramp = 0.0
        for j, feed in enumerate(u):
            t0, t1 = j * 2.0, (j + 1) * 2.0
            v0 = float(init[0] + 2.0 * np.sum(u[:j]))

            def rhs(t, mass):
                nonlocal rhs_calls, min_s_stage
                rhs_calls += 1
                vol = v0 + float(feed) * (t - t0)
                s_val = float(mass[2] / vol)
                min_s_stage = min(min_s_stage, s_val)
                s_pos = max(s_val, 0.0)
                factor = min(1.0, s_pos / 1e-5)
                a, b = [curve(s_pos) * factor for curve in reactor.curves]
                return np.array([
                    mass[0] * a[0],
                    mass[1] * b[0],
                    float(feed) * 100.0 + 0.18 * (mass[0] * a[1] + mass[1] * b[1]),
                ])

            sol = solve_ivp(rhs, (t0, t1), amounts, method="DOP853", rtol=5e-8, atol=5e-11, max_step=0.25)
            if not sol.success:
                raise RuntimeError(f"{pfile.name}: {sol.message}")
            ts = sol.t
            vs = v0 + float(feed) * (ts - t0)
            ss = sol.y[2] / vs
            min_s_accepted = min(min_s_accepted, float(np.min(ss)))
            for k in range(len(ts) - 1):
                if ss[k] < 1e-5 or ss[k + 1] < 1e-5:
                    time_in_ramp += float(ts[k + 1] - ts[k])
            amounts = sol.y[:, -1]

        if min_s_stage < 1e-5:
            v_end = float(init[0] + 2.0 * np.sum(u))
            conc_end = amounts / v_end
            depleted.append({
                "file": pfile.name,
                "case_id": rec["case_id"],
                "condition_id": rec["condition_id"],
                "target_ratio": rec["target_ratio"],
                "seed": rec["seed"],
                "method": rec["method"],
                "min_S_g_L": min_s_stage,
                "min_accepted_S_g_L": min_s_accepted,
                "terminal_S_g_L": float(conc_end[2]),
                "approx_time_in_ramp_h": time_in_ramp,
                "rhs_calls_at_direct_tol": rhs_calls,
                "terminal_B_gDW": float(amounts[0] + amounts[1]),
                "terminal_ratio": float(amounts[0] / amounts[1]),
            })
    return {
        "count": len(depleted),
        "negative_rhs_stage_count": sum(1 for row in depleted if row["min_S_g_L"] < 0.0),
        "min_accepted_S_g_L": min(row["min_accepted_S_g_L"] for row in depleted),
        "policies": depleted,
    }


def run_sensitivity_step() -> list[dict]:
    """Compare Equation (3.36) against central differences at step 1e-5 and 1e-4 g/L."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from benchmark import SCControlModel, pd_solve_generic  # noqa: E402

    sc = SCControlModel(epsilon=1e-6)
    meta_path = ROOT / "data/models/yeast_experimental/SCerevisiae_Model.mat"
    meta = next(v for k, v in sio.loadmat(meta_path, simplify_cells=True).items() if not k.startswith("__"))
    rxns = [str(x) for x in meta["rxns"]]
    rxn_names = [str(x) for x in meta["rxnNames"]]
    n_sc = len(sc.c)
    has_names = len(rxns) == n_sc

    mu = 1e-6
    h1, h2 = 1e-5, 1e-4
    results = []
    for s_val in (0.5, 2.0, 20.0):
        l0, u0 = sc.bounds(s_val)
        x0, lam0, zl0, zu0, _ = pd_solve_generic(sc.A, sc.b, sc.c, l0, u0, sc.bio, sc.glc, mu=mu, tol=3e-13)
        sl = x0 - l0
        su = u0 - x0
        diag_curv = mu / (sl ** 2) + mu / (su ** 2)
        rhs_top = (mu / (sl ** 2)) * sc.dl_dS(s_val)
        k_mat = bmat([[diags(diag_curv), sc.A.T], [sc.A, None]], format="csc")
        rhs_full = np.r_[rhs_top, np.zeros(len(sc.b))]
        sol_full = spsolve(k_mat, rhs_full)
        dv_ds = sol_full[:n_sc]

        lm1, um1 = sc.bounds(s_val - h1)
        xm1, *_ = pd_solve_generic(sc.A, sc.b, sc.c, lm1, um1, sc.bio, sc.glc, mu=mu, tol=3e-13, warm=(x0, lam0, zl0, zu0))
        lp1, up1 = sc.bounds(s_val + h1)
        xp1, *_ = pd_solve_generic(sc.A, sc.b, sc.c, lp1, up1, sc.bio, sc.glc, mu=mu, tol=3e-13, warm=(x0, lam0, zl0, zu0))
        fd1 = (xp1 - xm1) / (2.0 * h1)

        lm2, um2 = sc.bounds(s_val - h2)
        xm2, *_ = pd_solve_generic(sc.A, sc.b, sc.c, lm2, um2, sc.bio, sc.glc, mu=mu, tol=3e-13, warm=(x0, lam0, zl0, zu0))
        lp2, up2 = sc.bounds(s_val + h2)
        xp2, *_ = pd_solve_generic(sc.A, sc.b, sc.c, lp2, up2, sc.bio, sc.glc, mu=mu, tol=3e-13, warm=(x0, lam0, zl0, zu0))
        fd2 = (xp2 - xm2) / (2.0 * h2)

        diffs1 = np.abs(dv_ds - fd1)
        diffs2 = np.abs(dv_ds - fd2)
        fd_self = np.abs(fd1 - fd2)

        top_entries = []
        for idx in np.argsort(diffs1)[::-1][:10]:
            i = int(idx)
            raw_lb = float(sc.raw_lb[i])
            raw_ub = float(sc.raw_ub[i])
            top_entries.append({
                "index": i,
                "rxn_id": rxns[i] if has_names else None,
                "rxn_name": rxn_names[i] if has_names else None,
                "raw_lb": raw_lb if np.isfinite(raw_lb) else None,
                "raw_ub": raw_ub if np.isfinite(raw_ub) else None,
                "x0": float(x0[i]),
                "min_slack": float(min(sl[i], su[i])),
                "D_i": float(diag_curv[i]),
                "dv_dS_eq336": float(dv_ds[i]),
                "fd_h1e5": float(fd1[i]),
                "fd_h1e4": float(fd2[i]),
                "abs_diff_h1e5": float(diffs1[i]),
                "abs_diff_h1e4": float(diffs2[i]),
                "fd_h1e5_vs_h1e4": float(fd_self[i]),
            })
        results.append({
            "S_g_L": s_val,
            "dg_dS_diff_h1e5": float(diffs1[sc.bio]),
            "dvG_dS_diff_h1e5": float(diffs1[sc.glc]),
            "max_diff_h1e5": float(np.max(diffs1)),
            "max_diff_h1e4": float(np.max(diffs2)),
            "max_fd_h1e5_vs_h1e4": float(np.max(fd_self)),
            "median_diff_h1e5": float(np.median(diffs1)),
            "p95_diff_h1e5": float(np.percentile(diffs1, 95)),
            "count_gt_1e-2": int(np.sum(diffs1 > 1e-2)),
            "count_gt_1e-4": int(np.sum(diffs1 > 1e-4)),
            "count_gt_1e-6": int(np.sum(diffs1 > 1e-6)),
            "linear_system_inf_residual": float(np.max(np.abs(k_mat @ sol_full - rhs_full))),
            "top_10_discrepancies": top_entries,
        })
    return results


def _fva_highspy(a_csc, b_eq, c_bio, bio_idx, lb, ub, query_indices, tol_fracs=(0.0, 1e-6)):
    import highspy  # noqa: E402

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", 1)
    highs.setOptionValue("primal_feasibility_tolerance", 1e-9)
    highs.setOptionValue("dual_feasibility_tolerance", 1e-9)
    n_col, n_row = a_csc.shape[1], a_csc.shape[0]
    lp = highspy.HighsLp()
    lp.num_col_ = n_col
    lp.num_row_ = n_row
    lp.col_cost_ = -c_bio
    lp.col_lower_ = lb
    lp.col_upper_ = ub
    lp.row_lower_ = b_eq
    lp.row_upper_ = b_eq
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = a_csc.indptr
    lp.a_matrix_.index_ = a_csc.indices
    lp.a_matrix_.value_ = a_csc.data
    highs.passModel(lp)
    highs.run()
    assert highs.getModelStatus() == highspy.HighsModelStatus.kOptimal
    g_star = float(highs.getSolution().col_value[bio_idx])

    out = {}
    zeros_cost = np.zeros(n_col)
    all_idx = np.arange(n_col, dtype=np.int32)
    for tol_frac, label in ((0.0, "exact_100pct"), (1e-6, "near_opt_1e-6")):
        if tol_frac not in tol_fracs:
            continue
        lb_bio = max(float(lb[bio_idx]), g_star * (1.0 - tol_frac))
        highs.changeColBounds(int(bio_idx), lb_bio, float(ub[bio_idx]))
        out[label] = {}
        for name, idx in query_indices.items():
            highs.changeColsCost(n_col, all_idx, zeros_cost)
            highs.changeColCost(int(idx), 1.0)
            highs.run()
            assert highs.getModelStatus() == highspy.HighsModelStatus.kOptimal
            vmin = float(highs.getSolution().col_value[idx])
            highs.changeColCost(int(idx), -1.0)
            highs.run()
            assert highs.getModelStatus() == highspy.HighsModelStatus.kOptimal
            vmax = float(highs.getSolution().col_value[idx])
            out[label][name] = {
                "min": vmin,
                "max": vmax,
                "span": max(0.0, vmax - vmin),
                "raw_span": vmax - vmin,
            }
    return g_star, out


def run_fva() -> dict:
    """Check exchange-flux uniqueness at maximal growth in Sections 4.1.4.3 and 6.3.1."""
    for p in (
        ROOT / "research_completion/scripts",
        ROOT / "research_completion/scripts/figure11_zampar_2026-10-21",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import fit_batch  # noqa: E402
    from flux_model import FluxModel  # noqa: E402

    fit_sum = json.loads(
        (ROOT / "research_completion/runs/figure11_zampar_2026-10-21/fit_summary.json").read_text(encoding="utf-8")
    )
    p_opt = np.array([
        fit_sum["parameters"]["qGmax_mmol_gDW_h"],
        fit_sum["parameters"]["qOmax_mmol_gDW_h"],
        fit_sum["parameters"]["qEmax_mmol_gDW_h"],
        fit_sum["parameters"]["ATP_maintenance_mmol_gDW_h"],
    ])
    bm = fit_batch.BatchModel(epsilon=0)
    sol_traj = bm.simulate(p_opt, rtol=2e-8, atol=2e-10)
    ex_indices = {"glucose_r1714": bm.g, "ethanol_r1761": bm.e, "oxygen_r1992": bm.o}
    zampar_fva = []
    for t_eval in (-5.0, -1.0, 0.5, 4.0):
        y = sol_traj.sol(t_eval)
        lb, ub = bm.bounds_state(y, p_opt)
        g_star, ex_out = _fva_highspy(bm.A.tocsc(), bm.b, bm.c, bm.bio, lb, ub, ex_indices)
        zampar_fva.append({"t_h": t_eval, "state_X_G_E": y.tolist(), "g_star": g_star, "exchanges": ex_out})

    coculture_fva = {}
    for sp in ("SC", "KP"):
        fm = FluxModel(sp, epsilon=0)
        coculture_fva[sp] = []
        for s_val in (0.5, 2.0, 20.0):
            lb, ub = fm.bounds(s_val)
            g_star, ex_out = _fva_highspy(fm.A.tocsc(), fm.b, fm.c, fm.bio, lb, ub, {"v_glc": fm.g})
            coculture_fva[sp].append({
                "S_g_L": s_val,
                "g_star": g_star,
                "exact_100pct": ex_out["exact_100pct"]["v_glc"],
                "near_opt_1e-6": ex_out["near_opt_1e-6"]["v_glc"],
            })
    return {"zampar_sc_batch": zampar_fva, "coculture_sc_kp": coculture_fva}


def run_identifiability() -> dict:
    """Compute conditional log-parameter Jacobian and local uncertainty for Appendix B.1."""
    for p in (
        ROOT / "research_completion/scripts",
        ROOT / "research_completion/scripts/figure11_zampar_2026-10-21",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import fit_batch  # noqa: E402

    fit_sum = json.loads(
        (ROOT / "research_completion/runs/figure11_zampar_2026-10-21/fit_summary.json").read_text(encoding="utf-8")
    )
    p0 = np.array([
        fit_sum["parameters"]["qGmax_mmol_gDW_h"],
        fit_sum["parameters"]["qOmax_mmol_gDW_h"],
        fit_sum["parameters"]["ATP_maintenance_mmol_gDW_h"],
    ])
    logp0 = np.log(p0)

    train = [r for r in fit_batch.ROWS if r["split"] == "calibration"]
    times = np.array([float(r["time_relative_to_glucose_exhaustion_h"]) for r in train])
    inds = np.array([fit_batch.VARIABLES.index(r["variable"]) for r in train])
    obs = np.array([float(r["observed_value_as_published"]) for r in train])
    scales = np.array([2.0, 5.0, 2.0])[inds]
    counts = np.array([sum(inds == j) for j in inds])
    weights = 1.0 / scales / np.sqrt(counts)

    bm = fit_batch.BatchModel(epsilon=0)

    def eval_res(logp):
        p = np.array([np.exp(logp[0]), np.exp(logp[1]), 10.0, np.exp(logp[2])])
        sol = bm.simulate(p, rtol=2e-8, atol=2e-10)
        vals = sol.sol(times)
        vals[0] /= fit_batch.OD_FACTOR
        return (vals[inds, np.arange(len(times))] - obs) * weights

    r0 = eval_res(logp0)
    steps_out = {}
    for h in (1e-3, 2e-3):
        jac = np.zeros((len(obs), 3))
        for j in range(3):
            dp = np.zeros(3)
            dp[j] = h
            jac[:, j] = (eval_res(logp0 + dp) - eval_res(logp0 - dp)) / (2.0 * h)
        svals = np.linalg.svd(jac, compute_uv=False)
        cov_unit = np.linalg.inv(jac.T @ jac)
        dof = len(obs) - 3
        s2 = float(np.sum(r0 ** 2) / dof)
        se_logp = np.sqrt(np.diag(s2 * cov_unit))
        corr = cov_unit / np.outer(np.sqrt(np.diag(cov_unit)), np.sqrt(np.diag(cov_unit)))
        steps_out[f"h_{h:g}"] = {
            "n_obs": len(obs),
            "dof": dof,
            "weighted_rss": float(np.sum(r0 ** 2)),
            "sigma2_weighted": s2,
            "singular_values_J_logp": svals.tolist(),
            "condition_number_J_logp": float(svals[0] / svals[-1]),
            "params": {"qGmax": float(p0[0]), "qOmax": float(p0[1]), "mATP": float(p0[2])},
            "se_logp": dict(zip(["qGmax", "qOmax", "mATP"], se_logp.tolist())),
            "rel_se_percent": dict(zip(["qGmax", "qOmax", "mATP"], (100.0 * se_logp).tolist())),
            "se_linear_mmol_gDW_h": dict(zip(["qGmax", "qOmax", "mATP"], (p0 * se_logp).tolist())),
            "correlation_matrix": corr.tolist(),
            "pairwise_corr": {
                "qGmax_qOmax": float(corr[0, 1]),
                "qGmax_mATP": float(corr[0, 2]),
                "qOmax_mATP": float(corr[1, 2]),
            },
            "grad_norm_inf": float(np.max(np.abs(jac.T @ r0))),
        }
    return steps_out
