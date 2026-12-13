"""Report and poster figures from <out>/metrics.json (after src.evaluate).

  python -m analysis.plot_figures [--out experiments/cpu]

Writes analysis/figures/{reliability,risk_coverage,policy_frontier,routes}.{pdf,png}; with --poster, larger-type
two-panel variants analysis/figures/poster_{reliability,policy_frontier,routes}.{pdf,png} for the 48x36 in poster:
  reliability      reliability diagrams (test rows, bins pooled over seeds) for TMC, calibrated TMC, proposed
  risk_coverage    selective-prediction risk vs coverage (mean over seeds), plus late fusion and the map prior
  policy_frontier  edge-level false admission (pooled over seeds, Wilson 95%) vs unnecessary rejection
  routes           route false admission vs operator assists per route (simulated routes)
Colour: the three highlighted methods take the first three categorical slots of the dataviz reference palette
(validated all-pairs for CVD); baselines and ablations are gray and told apart by marker and line style.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data import ROOT

FIG = ROOT / 'analysis' / 'figures'
INK, INK_MUTED, GRID, GRAY = '#0b0b0b', '#52514e', '#e4e3df', '#8a8985'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
CONDS = {'none': 'Clean', 'map_flip': 'Stale map', 'adversarial': 'Adversarial', 'missing_lidar': 'Missing LiDAR'}
METHOD = {   # task-level methods: label, colour, marker, line style, z
    'proposed': ('Proposed', BLUE, 'o', '-', 6),
    'tmc': ('TMC', ORANGE, 's', '-', 5),
    'tmc_cal': ('TMC (cal.)', AQUA, 'D', '-', 5),
    'late': ('Late fusion', GRAY, '^', '--', 3),
    'map_only': ('Map prior', GRAY, 'v', ':', 2),
}
POLICY = {
    'b3_proposed': ('Proposed', BLUE, 'o', 7.0, 6),
    'b3_tmc': ('TMC', ORANGE, 's', 6.5, 5),
    'b3_tmc_cal': ('TMC (cal.)', AQUA, 'D', 6.0, 5),
    'b2_veto': ('Veto (B2)', GRAY, '^', 6.5, 4),
    'b0_map': ('Map only (B0)', GRAY, 'v', 6.5, 4),
    'b3_proposed_noage': ('−age', GRAY, 'P', 5.0, 3),
    'b3_proposed_notemporal': ('−temporal', GRAY, 'X', 5.0, 3),
    'b3_proposed_dempster': ('Dempster', GRAY, 'h', 5.0, 3),
}

plt.rcParams.update({
    'font.size': 7.5, 'axes.edgecolor': INK_MUTED, 'axes.labelcolor': INK, 'xtick.color': INK_MUTED,
    'ytick.color': INK_MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    'axes.titlesize': 8, 'axes.titleweight': 'bold', 'legend.frameon': False, 'lines.linewidth': 1.6,
    'savefig.dpi': 300,
})


def style_axes(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def bottom_legend(fig, ax, ncol=None, y=0.0):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=ncol or len(lab), bbox_to_anchor=(0.5, y), handletextpad=0.4,
               columnspacing=1.2)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)


def reliability(task, conds, name='reliability', h=2.4):
    fig, axes = plt.subplots(1, len(conds), figsize=(7.0, h), sharey=True)
    for ax, cond in zip(axes, conds):
        ax.plot([0.5, 1], [0.5, 1], color=GRAY, ls='--', lw=1, zorder=1)
        for m in ('tmc', 'tmc_cal', 'proposed'):
            bins = [b for b in task[cond].get(m, {}).get('reliability', []) if b['count'] >= 20]
            if not bins:
                continue
            label, col, mk, ls, z = METHOD[m]
            ax.plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], color=col, marker=mk, ms=4,
                    ls=ls, label=label, zorder=z, mec='white', mew=0.6)
        ax.set_title(CONDS[cond])
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel('confidence')
        style_axes(ax)
    axes[0].set_ylabel('accuracy')
    bottom_legend(fig, axes[0])
    save(fig, name)


def risk_coverage(task, conds, name='risk_coverage', h=2.4):
    fig, axes = plt.subplots(1, len(conds), figsize=(7.0, h), sharey=True)
    for ax, cond in zip(axes, conds):
        for m in ('map_only', 'late', 'tmc', 'tmc_cal', 'proposed'):
            rc = task[cond].get(m, {}).get('risk_coverage')
            if not rc:
                continue
            label, col, mk, ls, z = METHOD[m]
            ax.plot(rc['coverage'], rc['risk'], color=col, ls=ls, label=label, zorder=z,
                    lw=1.6 if col != GRAY else 1.1)
        ax.set_title(CONDS[cond])
        ax.set_xlabel('coverage (most confident rows)')
        ax.set_xlim(0, 1)
        style_axes(ax)
    axes[0].set_ylabel('error rate (risk)')
    bottom_legend(fig, axes[0])
    save(fig, name)


def policy_frontier(policy, conds, name='policy_frontier', h=2.5, xlabel='unnecess. rejection',
                    ylabel='false admission (edges)', legend_y=0.0):
    fig, axes = plt.subplots(1, len(conds), figsize=(7.0, h), sharey=True)
    for ax, cond in zip(axes, conds):
        b0 = policy[cond].get('b0_map', {}).get('false_admission_pooled')
        for p, (label, col, mk, ms, z) in POLICY.items():
            r = policy[cond].get(p)
            if not r or p == 'b0_map':
                continue
            fa = r['false_admission_pooled']
            y = fa['k'] / fa['n']
            x = r['unnecessary_rejection']['mean']
            lo, hi = fa['wilson95']
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=mk, color=col, ms=ms, mec='white', mew=0.6,
                        elinewidth=0.9, capsize=0, zorder=z, label=label)
        if b0:
            ax.text(0.03, 0.97, f'B0 (map only): {b0["k"] / b0["n"]:.2f}', transform=ax.transAxes, va='top',
                    color=INK_MUTED, fontsize=6.5)
        ax.set_title(CONDS[cond])
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.4, 1.0)
        style_axes(ax)
    axes[0].set_ylabel(ylabel)
    bottom_legend(fig, axes[0], ncol=4, y=legend_y)
    save(fig, name)


def routes(route, conds, name='routes', h=2.5):
    fig, axes = plt.subplots(1, len(conds), figsize=(7.0, h), sharey=True, sharex=True)
    for ax, cond in zip(axes, conds):
        for p, (label, col, mk, ms, z) in POLICY.items():
            r = route[cond]['policies'].get(p, {}).get('all')
            if not r:
                continue
            x, y = r['assists_per_route'], r['false_admission']
            ax.errorbar(x['mean'], y['mean'], xerr=x['std'], yerr=y['std'], fmt=mk, color=col, ms=ms, mec='white',
                        mew=0.6, elinewidth=0.9, capsize=0, zorder=z, label=label)
        ax.set_title(CONDS[cond])
        ax.text(0.97, 0.97, f'{route[cond]["stale_pairs"]} stale routes', transform=ax.transAxes, ha='right',
                va='top', color=INK_MUTED, fontsize=6.5)
        ax.set_xlabel('assists / route')
        style_axes(ax)
    axes[0].set_ylabel('route false admission')
    bottom_legend(fig, axes[0], ncol=4)
    save(fig, name)


def poster(m):
    """Two-panel variants with type large enough to read at ~2x print scale (placed ~14 in wide).

    Saved at 450 dpi so a ~6.5 in figure placed 14 in wide prints at >= 200 pixels per inch (SoE template)."""
    with plt.rc_context({'font.size': 11, 'axes.titlesize': 12, 'lines.linewidth': 2.0, 'savefig.dpi': 450}):
        reliability(m['task'], ['none', 'map_flip'], name='poster_reliability', h=4.0)
        policy_frontier(m['policy'], ['map_flip', 'adversarial'], name='poster_policy_frontier', h=3.6,
                        xlabel='unnecessary rejection\n(share of traversable edges rejected)',
                        ylabel='false admission\n(share of hazard edges admitted)', legend_y=-0.07)
        if m.get('route'):
            routes(m['route'], ['map_flip', 'adversarial'], name='poster_routes', h=3.3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default='experiments/cpu')
    ap.add_argument('--poster', action='store_true', help='also write the poster variants')
    args = ap.parse_args(argv)
    m = json.loads((ROOT / args.out / 'metrics.json').read_text())
    if args.poster:
        poster(m)
    task_conds = [c for c in ('none', 'map_flip', 'adversarial') if c in m['task']]
    pol_conds = [c for c in CONDS if c in m['policy']]
    reliability(m['task'], task_conds)
    risk_coverage(m['task'], task_conds)
    policy_frontier(m['policy'], pol_conds)
    if m.get('route'):
        routes(m['route'], [c for c in CONDS if c in m['route']])
    print('wrote', sorted(p.name for p in FIG.glob('*.pdf')))


if __name__ == '__main__':
    main()
