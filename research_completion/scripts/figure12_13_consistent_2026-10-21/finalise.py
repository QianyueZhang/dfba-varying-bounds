"""Validate, plot and describe the consistently solved reactor comparison."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RC=Path(__file__).resolve().parents[2];ROOT=RC.parent
OUT=RC/'runs/figure12_13_consistent_2026-10-21'
FIG=RC/'figures/figure12_13_consistent_2026-10-21';FIG.mkdir(parents=True,exist_ok=True)
KEYS=['biomass_g_L','glucose_g_L','ethanol_g_L','biomass_g','glucose_g','ethanol_g']
records={};trajectories={};summary={}
for mode in ['batch','fed_batch']:
    for method in ['concentration','direct']:
        record = json.loads((OUT / f'{mode}_{method}_audit.json').read_text())
        params = record['parameters']
        if (record['mode'] != mode or record['method'] != method
                or params.get('growth_coupling') != 'direct'
                or params['epsilon'] != 1e-6 or params['mu'] != 1e-8):
            raise ValueError(f'Unexpected settings for {mode} {method}. Run the current case first.')
        records[mode,method] = record
        trajectories[mode,method]=np.genfromtxt(OUT/f'{mode}_{method}_trajectory.csv',delimiter=',',names=True)
        d=trajectories[mode,method];flow=0 if mode=='batch' else .5
        assert d['time_h'][0] == 0 and np.all(np.diff(d['time_h'])>0) and d['time_h'][-1]==14
        np.testing.assert_allclose([d[k][-1] for k in KEYS],
                                   record['terminal'] + record['terminal_amount'], rtol=0, atol=1e-12)
        assert all(np.all(np.isfinite(d[k])) and np.min(d[k])>=0 for k in d.dtype.names)
        assert np.max(abs(d['volume_L']-(5+flow*d['time_h'])))<1e-12
        for name in ['biomass','glucose','ethanol']:
            assert np.max(abs(d[name+'_g']-d[name+'_g_L']*d['volume_L']))<1e-12
        assert np.all(d['glucose_g']<=112.5+flow*22.5*d['time_h']+1e-10)
        for row in records[mode,method]['sampled_checks']:
            assert row['minimum_slack']>0 and -1e-8<=row['LP_gap']<=row['nominal_gap_bound']+1e-8
    a=trajectories[mode,'concentration'];b=trajectories[mode,'direct']
    delta={key:float(np.max(abs(a[key]-PchipInterpolator(b['time_h'],b[key])(a['time_h']))))for key in KEYS}
    summary[mode]={'concentration_vs_amount_max_abs':delta,
        'concentration_vs_amount_terminal_abs': {k: float(abs(a[k][-1] - b[k][-1])) for k in KEYS},
        'adopted_terminal':[float(b[k][-1])for k in KEYS],
        'direct_events':records[mode,'direct']['events'],'concentration_events':records[mode,'concentration']['events'],
        'maximum_concentration_equality_residual':max(r['equality_residual']for r in records[mode,'concentration']['sampled_checks']),
        'maximum_concentration_primal_dual_residual':max(r['primal_dual_residual']for r in records[mode,'concentration']['sampled_checks']),
        'minimum_concentration_slack':min(r['minimum_slack']for r in records[mode,'concentration']['sampled_checks']),
        'maximum_direct_equality_residual':max(r['equality_residual']for r in records[mode,'direct']['sampled_checks']),
        'maximum_direct_primal_dual_residual':max(r['primal_dual_residual']for r in records[mode,'direct']['sampled_checks']),
        'maximum_LP_gap':max(r['LP_gap']for r in records[mode,'direct']['sampled_checks']),
    }
    assert summary[mode]['minimum_concentration_slack']>0
    assert summary[mode]['maximum_concentration_equality_residual']<1e-9
    assert summary[mode]['maximum_direct_primal_dual_residual']<1e-9
    assert max(delta[k] for k in KEYS[:3])<1e-3,summary[mode]

STYLES = {
    "batch": dict(label="Batch", color="#1f4e79", linestyle="-", marker="s"),
    "fed_batch": dict(label="Fed-batch", color="#ad4e32", linestyle="--", marker="^"),
}
VOLUME = ("volume_L", "Volume (L)", 13, 2)
CONCENTRATIONS = [
    ("biomass_g_L", "Biomass (gDW L$^{-1}$)", 8, 2),
    ("glucose_g_L", "Glucose (g L$^{-1}$)", 24, 5),
    ("ethanol_g_L", "Ethanol (g L$^{-1}$)", 6.5, 1),
    VOLUME,
]
AMOUNTS = [
    ("biomass_g", "Biomass amount (gDW)", 95, 20),
    ("glucose_g", "Glucose amount (g)", 160, 40),
    ("ethanol_g", "Ethanol amount (g)", 70, 10),
    VOLUME,
]


def draw(runs, panels, filename):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.1), sharex=True, layout="constrained")
    for index, (axis, panel) in enumerate(zip(axes.flat, panels)):
        key, label, top, step = panel
        peak = max(float(np.max(run[key])) for run in runs.values())
        top = max(top, 1.06 * peak)
        for mode, run in runs.items():
            values = run[key]
            if not np.all(np.isfinite(values) & (values >= 0)):
                raise ValueError(f"Invalid {key} values in {mode}")
            # Stagger symbols where batch and fed-batch values coincide.
            offset = 0 if mode == "batch" else 14
            axis.plot(
                run["time_h"], values, **STYLES[mode],
                linewidth=1.7, markersize=4, markerfacecolor="white",
                markevery=(offset, 28),
            )
        axis.set(
            xlim=(-0.25, 14.25), xticks=np.arange(0, 15, 2),
            ylim=(-0.025 * top, top), yticks=np.arange(0, top + 1e-10, step),
            ylabel=label,
        )
        axis.grid(axis="y", alpha=0.2)
        axis.text(-0.13, 1.04, f"({'abcd'[index]})", transform=axis.transAxes, fontweight="bold")
        if index >= 2:
            axis.set_xlabel("Time (h)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.savefig(FIG / f'{filename}.png', dpi=300)
    fig.savefig(FIG / f'{filename}.svg', metadata={'Date': None})
    plt.close(fig)


plt.rcParams.update({
    "font.size": 10,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "consistent-reactor-2026-10-21",
})
runs = {mode: trajectories[mode, 'direct'] for mode in STYLES}
draw(runs, CONCENTRATIONS, "figure_12")
draw(runs, AMOUNTS, "figure_13")

report={'adopted_method':'Direct KKT amount integration, independently checked against a separate concentration-balance implementation at different integration tolerances',
    'verification_checks':['Finite nonnegative output states','Strictly increasing time ending at14h','Analytic volume identity','Concentration-times-volume amount identities','Glucose inventory no greater than initial inventory plus feed','Positive sampled slacks','Nonnegative LP objective gaps within2nmu','Independent concentration/amount agreement','Sampled KKT and equality residuals'],
    'comparison':summary,
    'artifacts':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}for p in sorted(OUT.glob('*_trajectory.csv'))]+[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}for p in sorted(FIG.glob('*'))]}
(OUT/'validation_and_adoption.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(summary,indent=2))
