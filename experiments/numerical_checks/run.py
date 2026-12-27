"""Verify archived calculations or run one named study with local outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "local_results"
CONTROL = ("yeast_control/SC_Model.mat", "yeast_control/SCerevisiae_Data.mat")
YEAST_EXP = ("yeast_experimental/SC_Model.mat", "yeast_experimental/SCerevisiae_Data.mat")
INPUTS = {
    "sensitivity": CONTROL,
    "wiebe": ("yeast_experimental/SCerevisiae_Model.mat", "yeast_experimental/SCerevisiae_Data.mat"),
    "companion": (*CONTROL, "diauxic/E-coli_Model.mat", "diauxic/iJR904.mat"),
    "variational": (),
    "mlp-stopping": (),
    "depleted-survey": (),
    "sensitivity-step": (*CONTROL, "yeast_experimental/SCerevisiae_Model.mat"),
    "fva": (*YEAST_EXP, *CONTROL, "yeast_control/KP_Model.mat", "yeast_control/KPhaffii_Data.mat"),
    "identifiability": YEAST_EXP,
}


def read(path):
    return path.read_text(encoding="utf-8")


def write(name, values):
    (OUT / name).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(hashes):
    checks = {}
    def reference(name):
        return json.loads(read(HERE / "reference" / (name + ".json")))

    release = json.loads(read(ROOT / "release_manifest.json"))
    for entry in release["files"]:
        path = entry["path"]
        if path.startswith("experiments/numerical_checks/"):
            checks[path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == entry["sha256"]
    checks["manifest includes the companion study"] = "experiments/numerical_checks/reference/companion.json" in checks
    reactions = reference("sensitivity")
    rows = reactions["eq336_parametric_sensitivity_checks"]
    checks["sensitivity points"] = [q["S_g_L"] for q in rows] == [0.5, 2.0, 20.0]
    for q in rows:
        for key in ("dg_dS", "dvG_dS"):
            difference = abs(q[key + "_eq336"] - q[key + "_central_fd"])
            checks[f'{key} at {q["S_g_L"]}'] = math.isclose(difference, q[key + "_abs_diff"])
        checks[f'diagonal spread at {q["S_g_L"]}'] = math.isclose(q["D_max"] / q["D_min"], q["D_cond_diag"])
    wiebe = reference("wiebe_anaerobic_diagnosis")
    checks["Wiebe glucose basis"] = math.isclose(wiebe["input_glucose_mmol_gDW_h"], 37.1 / 6)
    for key, value in (("batch_fitted_5.565", 0.0672), ("recalibrated_1.016", 0.112)):
        cases = wiebe["cases"][key]
        checks[key] = len(cases) == 4 and all(
            math.isclose(row["growth_h_inv"], value if case == "omit_heme_a_and_lipid_demand" else 0,
                         rel_tol=0.005, abs_tol=1e-10) for case, row in cases.items()
        )
    companion = reference("companion")
    for field, file in (("raw", "iJR904.mat"), ("processed", "E-coli_Model.mat")):
        checks[field + " model identity"] = companion["ecoli_ijr904_provenance"][field + "_mat_sha256"] == hashes["diauxic/" + file]
    network = companion["ecoli_ijr904_provenance"]
    checks["joint dimension"] = reactions["sc_bound_census"]["total_fluxes"] + network["shape"][1] == 4568
    nn = companion["neural_surrogate"]
    for name, record in (("SLSQP", companion["best_slsqp_direct_kkt"]), ("seed 736", nn["seed736_direct_kkt"])):
        error = abs(1 - record["terminal_X1_gDW_L"] / record["terminal_X2_gDW_L"])
        checks[name + " KKT ratio error"] = math.isclose(100 * error, record["abs_ratio_error_percent"])
        checks[name + " KKT objective"] = math.isclose(error ** 2, record["objective_J"])
    corrections = nn["correction_runs"]
    checks["proposal seeds"] = [r["seed"] for r in corrections] == list(range(736, 741))
    for row in corrections:
        for stage in ("before", "after"):
            checks[f'{row["seed"]} {stage} table ratio error'] = math.isclose(
                math.sqrt(row[stage + "_J"]) * 100, row[stage + "_ratio_err_pct"])
    for method, row in companion["optimiser_summary"].items():
        checks[method + " threshold counts"] = row["reached_1e-4_count"] == row["reached_1e-6_count"] == 5
    table = companion["ecoli_pchip_table"]
    checks["timing ratio"] = math.isclose(1000 * table["single_direct_kkt_rollout_s"] /
                                           table["single_pchip_rollout_ms"], table["table_speedup_factor"])
    var = reference("variational")
    fd = var["stored_finite_difference_reference"]
    policies = ROOT / "experiments/constrained_control/reference/results/policies"
    for method, prefix, reduction in (("mlp", "mlp", 85.9), ("direct_single_start", "direct_ss", 84.2)):
        counts = [json.loads(read(path))["actual_unique_mechanistic_evaluations"]
                  for path in policies.glob("*_" + method + ".json")]
        block = var[method + "_analytic_variational"]
        checks[method + " policy count"] = len(counts) == block["runs"] == 36
        checks[method + " finite difference total"] = sum(counts) == fd[prefix + "_total_evaluations"]
        checks[method + " finite difference median"] = statistics.median(counts) == fd[prefix + "_median_evaluations"]
        checks[method + " reduction (%)"] = round(100 * (1 - block["total_unique_evaluations"] / sum(counts)), 1) == reduction
    supp = reference("supplementary_checks")
    checks["manifest includes supplementary checks"] = "experiments/numerical_checks/reference/supplementary_checks.json" in checks
    checks["manifest includes depleted direct KKT"] = "experiments/numerical_checks/reference/direct_depleted_C1_r2_mlp.json" in checks
    step_rows = supp["sensitivity_step_scaling"]
    checks["sensitivity step points"] = [row["S_g_L"] for row in step_rows] == [0.5, 2.0, 20.0]
    checks["sensitivity 10x step drop"] = all(
        row["max_diff_h1e4"] < 0.15 * row["max_diff_h1e5"] for row in step_rows
    )
    fva = supp["fva_exchange_uniqueness"]
    checks["Zampar FVA exchange uniqueness"] = len(fva["zampar_sc_batch"]) == 4 and all(
        all(ex["span"] <= 3e-9 for ex in row["exchanges"]["exact_100pct"].values())
        for row in fva["zampar_sc_batch"]
    )
    checks["co-culture FVA glucose uniqueness"] = all(
        len(fva["coculture_sc_kp"][sp]) == 3 and all(row["exact_100pct"]["span"] <= 5e-12 for row in fva["coculture_sc_kp"][sp])
        for sp in ("SC", "KP")
    )
    ident = supp["calibration_identifiability"]["h_0.001"]
    checks["identifiability condition number"] = math.isclose(ident["condition_number_J_logp"], 17.7265, rel_tol=1e-3)
    checks["identifiability qO-mATP correlation"] = math.isclose(ident["pairwise_corr"]["qOmax_mATP"], 0.9572, rel_tol=1e-3)
    mlp_10k = [row for row in supp["conditional_mlp_stopping"] if row["max_iter"] == 10000]
    checks["MLP 10k stopping iterations"] = [row["n_iter"] for row in mlp_10k] == [1922, 1827, 1981]
    checks["MLP 10k ftol stopping"] = all(
        "RELATIVE REDUCTION OF F" in row["lbfgs_message"] and row["max_abs_grad"] > 1e-4 for row in mlp_10k
    )
    dep_survey = supp["depleted_regime_survey"]
    checks["depleted policy count"] = dep_survey["count"] == 39 and len(dep_survey["policies"]) == 39
    checks["depleted negative RHS stages"] = dep_survey["negative_rhs_stage_count"] == 13
    dep_kkt = reference("direct_depleted_C1_r2_mlp")
    checks["depleted direct KKT solves"] = (
        dep_kkt["status"] == "completed"
        and dep_kkt["nominal_feasible"] is True
        and dep_kkt["KKT_diagnostics"]["KKT_successful_solves"] == dep_kkt["KKT_diagnostics"]["KKT_solve_attempts"] == 2596
    )
    checks["depleted direct KKT endpoint"] = (
        math.isclose(dep_kkt["terminal_biomass_gDW"], 84.4643, rel_tol=1e-4)
        and math.isclose(dep_kkt["absolute_log_ratio_target_error"], 0.008968, rel_tol=1e-3)
    )
    report = {"passed": all(checks.values()), "checks_total": len(checks), "checks_passed": sum(checks.values()),
              "failed": [label for label, passed in checks.items() if not passed], "checks": checks}
    write("verification.json", report)
    print(f'{report["checks_passed"]}/{len(checks)} record checks passed', report["failed"])
    if not report["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["verify", *INPUTS])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    models = json.loads(read(ROOT / "data/model_inputs.json"))["inputs"]
    hashes = {row["path"].removeprefix("data/models/"): row["sha256"] for row in models}
    if args.study == "verify":
        return verify(hashes)
    for name in INPUTS[args.study]:
        path = ROOT / "data/models" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            parser.error(f"Missing or different model input: {name}. See docs/model_inputs.md.")
    if args.study in ("wiebe", "variational"):
        subprocess.run([sys.executable, HERE / (args.study + ".py")], check=True)
        return
    if args.study in ("mlp-stopping", "depleted-survey", "sensitivity-step", "fva", "identifiability"):
        import supplementary
        runners = {
            "mlp-stopping": supplementary.run_mlp_stopping,
            "depleted-survey": supplementary.run_depleted_survey,
            "sensitivity-step": supplementary.run_sensitivity_step,
            "fva": supplementary.run_fva,
            "identifiability": supplementary.run_identifiability,
        }
        write(args.study.replace("-", "_") + ".json", runners[args.study]())
        return
    import benchmark
    function = (benchmark.run_diagnostic_1_ch3 if args.study == "sensitivity"
                else benchmark.run_diagnostic_3_energy_consistent_coculture)
    write(args.study + ".json", function())


if __name__ == "__main__":
    main()
