"""Variational and finite-difference comparisons for 36 locked cases."""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

PUB_CODE = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "local_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PUB_CODE / "experiments/adaptive_feedback/scripts"))
from model import Reactor as VariationalReactor, initial_state as var_init

cc_dir = PUB_CODE / "experiments/constrained_control"
sys.path.insert(0, str(cc_dir / "scripts"))
from simulator import sample_feeds

pol_dir = cc_dir / "reference/results/policies"
mlp_files = sorted(pol_dir.glob("*_mlp.json"))
direct_ss_files = sorted(pol_dir.glob("*_direct_single_start.json"))
assert len(mlp_files) == 36 and len(direct_ss_files) == 36, (len(mlp_files), len(direct_ss_files))


class BudgetEnd(Exception):
    pass


v_reactor = VariationalReactor()
results_cmp = {}

for mode, src_files, use_proposal in [
    ("mlp_analytic_variational", mlp_files, True),
    ("direct_single_start_analytic_variational", direct_ss_files, False),
]:
    runs = []
    eval_counts = []
    feasible_count = 0
    biomasses = []
    paired_biomass_pct_diffs = []
    t_start_all = time.perf_counter()
    for pf in src_files:
        rec = json.loads(pf.read_text())
        r0, s0 = rec["condition"]
        target = float(rec["target_ratio"])
        zt = math.log(target)
        y0 = var_init(r0, s0)
        if use_proposal:
            u0 = np.asarray(rec["proposal"]["selected_prediction"]["u"], float)
        else:
            ci = int(rec["condition_id"])
            ti = [0.5, 1.0, 2.0].index(target)
            seed = int(rec["seed"])
            rng = np.random.default_rng(seed + 10000 * ci + 100 * ti)
            u0 = sample_feeds(rng, 3)[0]

        cache = {}
        trace = []

        def eval_traj(u_vec):
            u_arr = np.asarray(u_vec, float)
            key = u_arr.tobytes()
            if key not in cache:
                if len(cache) >= 300:
                    raise BudgetEnd()
                q = v_reactor.predict(y0, u_arr, gradients=True, tight=False)
                q["err"] = abs(q["z"] - zt)
                q["u"] = u_arr.copy()
                cache[key] = q
                trace.append(q)
            return cache[key]

        cons = [
            {"type": "ineq", "fun": lambda u: 1.8 - (0.5 + 2.0 * float(np.sum(u))), "jac": lambda u: -2.0 * np.ones(7)},
            {"type": "ineq", "fun": lambda u: 0.009 - (eval_traj(u)["z"] - zt), "jac": lambda u: -eval_traj(u)["jz"]},
            {"type": "ineq", "fun": lambda u: 0.009 + (eval_traj(u)["z"] - zt), "jac": lambda u: eval_traj(u)["jz"]},
        ]

        def obj_and_grad(u):
            q = eval_traj(u)
            B = q["B"]
            grad_B = B * q["jlogB"]
            return -B / 100.0, -grad_B / 100.0

        try:
            minimize(
                lambda u: obj_and_grad(u)[0],
                u0,
                jac=lambda u: obj_and_grad(u)[1],
                method="SLSQP",
                bounds=[(0.0, 0.2)] * 7,
                constraints=cons,
                options={"maxiter": 300, "ftol": 1e-8},
            )
        except BudgetEnd:
            pass

        margin_feas = [q for q in trace if q["err"] <= 0.009 + 1e-7 and q["V"] <= 1.8 + 1e-8]
        best_q = max(margin_feas, key=lambda q: q["B"]) if margin_feas else min(trace, key=lambda q: max(0.0, q["err"] - math.log(1.01)))
        tight_q = v_reactor.predict(y0, best_q["u"], gradients=False, tight=True)
        is_feas = abs(tight_q["z"] - zt) <= math.log(1.01) and tight_q["V"] <= 1.8 + 1e-8
        feasible_count += int(is_feas)
        runs.append({
            "reference": pf.name, "evaluations": len(cache), "feasible": bool(is_feas),
            "terminal_biomass_gDW": float(tight_q["B"]),
            "terminal_volume_L": float(tight_q["V"]),
            "terminal_log_ratio": float(tight_q["z"]),
            "selected_control": best_q["u"].tolist(),
        })
        eval_counts.append(len(cache))
        biomasses.append(tight_q["B"])
        fd_B = float(rec["tight_verification"]["biomass_amount_gDW"])
        paired_biomass_pct_diffs.append(100.0 * (tight_q["B"] - fd_B) / fd_B)

    total_sec = time.perf_counter() - t_start_all
    results_cmp[mode] = {
        "runs": len(src_files),
        "case_records": runs,
        "feasible_count": feasible_count,
        "total_unique_evaluations": int(sum(eval_counts)),
        "median_evaluations": float(np.median(eval_counts)),
        "iqr_evaluations": [float(np.percentile(eval_counts, 25)), float(np.percentile(eval_counts, 75))],
        "online_seconds": total_sec,
        "mean_terminal_biomass_gDW": float(np.mean(biomasses)),
        "paired_biomass_pct_diff_range_vs_fd": [float(min(paired_biomass_pct_diffs)), float(max(paired_biomass_pct_diffs))],
        "paired_biomass_pct_diff_median_vs_fd": float(np.median(paired_biomass_pct_diffs)),
    }
    print(f"  {mode}: feas={feasible_count}/36, total_evals={sum(eval_counts)}, med_evals={np.median(eval_counts):.1f}, sec={total_sec:.2f}s", flush=True)

stored_fd_mlp_evals = [json.loads(pf.read_text())["actual_unique_mechanistic_evaluations"] for pf in mlp_files]
stored_fd_ss_evals = [json.loads(pf.read_text())["actual_unique_mechanistic_evaluations"] for pf in direct_ss_files]
results_cmp["stored_finite_difference_reference"] = {
    "mlp_total_evaluations": int(sum(stored_fd_mlp_evals)),
    "mlp_median_evaluations": float(np.median(stored_fd_mlp_evals)),
    "direct_ss_total_evaluations": int(sum(stored_fd_ss_evals)),
    "direct_ss_median_evaluations": float(np.median(stored_fd_ss_evals)),
}

(OUT_DIR / "variational.json").write_text(json.dumps(results_cmp, indent=2) + "\n")
