"""Render deterministic vector plots of the frozen numerical outputs only."""
from pathlib import Path
import hashlib
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
EXPECTED = {
    'phase_checks.json': '45ef49cbf680bca2b7a5848492c333eab41ce125401c028e2063ec11988533f6',
    'crossover_checks.json': '50728c39b090af1d453e683794289cb5ea45cd3d62be1b5ff8bea230a675cf34',
}

def load(name):
    raw = (HERE / 'data' / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED[name]:
        raise ValueError(f'Unexpected file digest: {name}')
    return json.loads(raw)

fixed = load('phase_checks.json')
moving = load('crossover_checks.json')
assert len(fixed['subcritical']) == 12 and len(fixed['root_checks']) == 20
assert len(fixed['near_collisions']) == 12 and len(fixed['symbolic_alias']) == 3
assert len(moving['cubic']) == 9 and len(moving['moving']) == 24
plt.rcParams.update({'font.size': 8.6, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
                     'legend.fontsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42,
                     'figure.dpi': 140, 'savefig.bbox': 'tight'})
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#333333']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X']

def lines_with_flags(ax, rows, key, get, color, marker, label):
    rows = sorted(rows, key=key)
    xs = [key(r) for r in rows]
    ys = [get(r) for r in rows]
    ax.plot(xs, ys, color=color, lw=1.1, alpha=.7, label=label)
    for r, x, y in zip(rows, xs, ys):
        ok = r.get('numerically_resolved', r.get('status') == 'ok')
        ax.plot(x, y, marker=marker, ms=4.8, mec=color,
                mfc=color if ok else 'white', mew=1.05, linestyle='none')

fig, ax = plt.subplots(2, 2, figsize=(7.1, 5.6), layout='constrained')
for i, eps in enumerate(sorted(set(r['eps'] for r in fixed['subcritical']))):
    rows = [r for r in fixed['subcritical'] if r['eps'] == eps]
    lines_with_flags(ax[0,0], rows, lambda r:r['L'], lambda r:r['orders'][-1]['D_over_Debye'],
                     COLORS[i], MARKERS[i], rf'$\varepsilon={eps:g}$')
ax[0,0].set(title='(a) Smooth law: KL / Debye equivalent', xlabel='$L$', ylabel='Ratio')
ax[0,0].legend(loc='upper right',fontsize=7,framealpha=0.9)
for i, eps in enumerate(sorted(set(r['eps'] for r in fixed['root_checks']))):
    rows = [r for r in fixed['root_checks'] if r['eps'] == eps]
    lines_with_flags(ax[0,1], rows, lambda r:r['L'],
                     lambda r:r['orders'][-1]['ratios']['D_scaled']/r['orders'][-1]['ratios']['D_target'],
                     COLORS[i], MARKERS[i], rf'$\varepsilon={eps:g}$')
    lines_with_flags(ax[1,0], rows, lambda r:r['L'],
                     lambda r:r['orders'][-1]['ratios']['V_over_D']/r['orders'][-1]['ratios']['V_over_D_target'],
                     COLORS[i], MARKERS[i], rf'$\varepsilon={eps:g}$')
ax[0,1].set(title='(b) Cusp and folds: KL / equivalent', xlabel='$L$', ylabel='Ratio')
ax[0,1].legend(loc='upper right')
ax[1,0].set(title='(c) Cusp and folds: variance ratio', xlabel='$L$', ylabel='$(V/D)$/limit')
for i, L in enumerate(sorted(set(r['L'] for r in fixed['near_collisions']))):
    for sign, r in enumerate([r for r in fixed['near_collisions'] if r['L'] == L]):
        x=r['fold_residue_cyclic_gap']; vals=r['orders'][-1]['ratios']; y=vals['D_scaled']/vals['D_target']
        ax[1,1].plot(x, y, marker=MARKERS[i], ms=5, mec=COLORS[i],
                     mfc=COLORS[i] if r['numerically_resolved'] else 'white', linestyle='none',
                     label=fr'Near collision, $L={L}$' if sign==0 else None)
for i, r in enumerate(fixed['symbolic_alias']):
    x=r['fold_residue_cyclic_gap']; vals=r['orders'][-1]['ratios']; y=vals['D_scaled']/vals['D_target']
    ax[1,1].plot(x,y,marker='D',ms=5,mec=COLORS[2],mfc='white',linestyle='none',
                 label='Float alias' if i==0 else None)
ax[1,1].set(title='(d) Fold residue collision checks', xlabel='Cyclic residue gap', ylabel='KL / equivalent', xscale='log')
ax[1,1].legend(loc='upper left',fontsize=7.1)
for a in ax.flat:
    a.axhline(1,ls='--',c='#777777',lw=.8,zorder=0)
    a.grid(axis='y',alpha=.16)
for a in (ax[0,0],ax[0,1],ax[1,0]):
    a.set_xscale('log',base=2)
    ticks=[16,64,256,1024,4096]
    a.set_xticks(ticks)
    a.set_xticklabels([str(k) for k in ticks])
    a.set_xlim(12,5400 if a is not ax[0,0] else 1400)
ax[1,0].legend(handles=[Line2D([0],[0],marker='o',color='#555555',mfc='#555555',ls='none',label='Resolved'),
                        Line2D([0],[0],marker='o',color='#555555',mfc='white',ls='none',label='Unresolved')],loc='center left',bbox_to_anchor=(0,0.36),fontsize=7)
fig.savefig(HERE / 'paper' / 'figures' / 'fixed_regimes.pdf')
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.25), layout='constrained')
for i,k in enumerate(['D','D_rev','H2','V']):
    rows=sorted(moving['cubic'],key=lambda r:r['c'])
    axs[0].plot([r['c'] for r in rows],[r['orders'][-1][k] for r in rows],marker=MARKERS[i],
                ms=4.2,lw=1.1,color=COLORS[i],label={'D':'Forward KL','D_rev':'Reverse KL','H2':r'$H^2$','V':'Variance'}[k])
axs[0].set(title='(a) Independently integrated cubic constants',xlabel='$c$',ylabel='Integral constant',xscale='symlog',yscale='log')
axs[0].set_xticks([-64,-16,-4,-1,0,1,4,16,64]); axs[0].set_xticklabels(['−64','−16','−4','−1','0','1','4','16','64'],rotation=30)
axs[0].legend(loc='lower center')
for i,c in enumerate(sorted(set(r['c'] for r in moving['moving']))):
    rows=sorted([r for r in moving['moving'] if r['c']==c],key=lambda r:r['L'])
    axs[1].plot([r['L'] for r in rows],[r['ratio_to_cubic']['D'] for r in rows],marker=MARKERS[i],ms=4.2,lw=1.1,color=COLORS[i],label=f'$c={c:g}$')
axs[1].axhline(1,c='#777777',ls='--',lw=.8)
axs[1].set(title='(b) Finite phase law / cubic KL constant',xlabel='$L$',ylabel=r'$\sqrt{L}D/C_F(c)$',xscale='log',yscale='log')
axs[1].set_xticks([64,256,1024,4096]); axs[1].set_xticklabels(['64','256','1024','4096'])
axs[1].legend(loc='lower right',ncol=2)
for a in axs: a.grid(axis='y', alpha=.16)
fig.savefig(HERE / 'paper' / 'figures' / 'crossover.pdf')
plt.close(fig)
