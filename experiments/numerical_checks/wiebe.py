#!/usr/bin/env python3
"""Exact stoichiometric precursor diagnosis for Wiebe et al. (2008) 0% O2 chemostat condition
at the exact archived input glucose uptake q_G = 37.1 / 6 = 6.183333333333334 mmol gDW^-1 h^-1.
"""
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

PUB_CODE = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "local_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

meta = next(v for k, v in sio.loadmat(PUB_CODE / "data/models/yeast_experimental/SCerevisiae_Model.mat", simplify_cells=True).items() if not k.startswith("__"))
raw = next(v for k, v in sio.loadmat(PUB_CODE / "data/models/yeast_experimental/SCerevisiae_Data.mat", simplify_cells=True).items() if not k.startswith("__"))

S_full = csc_matrix(meta["S"])
rxns = [str(x) for x in meta["rxns"]]
rxn_names = [str(x) for x in meta["rxnNames"]]
mets = [str(x) for x in meta["mets"]]
met_names = [str(x) for x in meta["metNames"]]

lb0 = np.maximum(np.asarray(raw["lb"], float).ravel(), -1000.0)
ub0 = np.minimum(np.asarray(raw["ub"], float).ravel(), 1000.0)

idx_glc = rxns.index("r_1714")
idx_o2 = rxns.index("r_1992")
idx_bio = rxns.index("r_2111")
idx_assy = rxns.index("r_4041")
idx_eth = rxns.index("r_1761")
idx_erg = rxns.index("r_1757")
idx_ole = rxns.index("r_2189")
idx_atpm = 203  # r_0227

q_glc_wiebe_0 = 37.1 / 6.0  # 6.183333333333334 mmol gDW^-1 h^-1

lb_an = lb0.copy()
ub_an = ub0.copy()
lb_an[idx_glc] = -q_glc_wiebe_0
ub_an[idx_glc] = 0.0
lb_an[idx_o2] = 0.0
ub_an[idx_o2] = 0.0

row_lipid = mets.index("s_1096[c_03]")
row_heme_a = mets.index("s_3714[c_03]")
c_bio = np.zeros(S_full.shape[1])
c_bio[idx_bio] = -1.0

cases = {}
for m_label, m_val in [("recalibrated_1.016", 1.0160643809357977), ("batch_fitted_5.565", 5.565032869183548)]:
    cases[m_label] = {}
    for s_label, drop_rows, open_erg_ole in [
        ("archived_medium", [], False),
        ("ergosterol_oleate_only", [], True),
        ("ergosterol_oleate_omit_heme_a_only", [row_heme_a], True),
        ("omit_heme_a_and_lipid_demand", [row_heme_a, row_lipid], False),
    ]:
        S_mod = S_full.tolil()
        for r in drop_rows:
            S_mod[r, idx_assy] = 0.0
        lb_t = lb_an.copy()
        lb_t[idx_atpm] = m_val
        if open_erg_ole:
            lb_t[idx_erg] = -1000.0
            lb_t[idx_ole] = -1000.0
        res = linprog(c_bio, A_eq=S_mod.tocsc(), b_eq=np.zeros(S_full.shape[0]), bounds=np.c_[lb_t, ub_an], method="highs")
        if not res.success:
            raise RuntimeError(f"{m_label}/{s_label}: {res.message}")
        g_opt = float(-res.fun)
        eth_opt = float(res.x[idx_eth])
        cases[m_label][s_label] = {"growth_h_inv": g_opt, "ethanol_mmol_gDW_h": eth_opt}

out_p = OUT_DIR / "wiebe_anaerobic_diagnosis.json"
out_p.write_text(json.dumps({"input_glucose_mmol_gDW_h": q_glc_wiebe_0, "cases": cases}, indent=2) + "\n")
print(json.dumps({"input_glucose_mmol_gDW_h": q_glc_wiebe_0, "cases": cases}, indent=2))
