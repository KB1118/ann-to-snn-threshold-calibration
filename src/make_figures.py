"""
Regenerate the three report figures in results/pipeline/ from results/pipeline/results.json.

Usage (from repository root):
    python src/make_figures.py
"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE_DIR = os.path.join(REPO_ROOT, 'results', 'pipeline')
RESULTS_PATH = os.path.join(PIPE_DIR, 'results.json')

COLORS = {'max': '#7f7f7f', 'p999': '#1f77b4', 'lsq': '#d62728'}
LABELS = {'max': 'max-norm (MaxNorm)', 'p999': 'p99.9 (RobustNorm)', 'lsq': 'lsq (ours)'}
ARCH_TITLES = {'vgg_small': 'VGGSmall', 'resnet20': 'ResNet20'}
DS_TITLES = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100'}
RULES = ['max', 'p999', 'lsq']


def main():
    with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
        res = json.load(f)

    t_list = res['T_LIST']
    datasets = ['cifar10', 'cifar100']
    archs = ['vgg_small', 'resnet20']

    def get_curve(ds, arch, rule):
        return sorted(res['models'][ds]['rules'][f'{arch}/{rule}']['curve'], key=lambda p: p['T'])

    # ── Figure 1: Accuracy vs Timesteps T ─────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for i, ds in enumerate(datasets):
        ann_accs = res['ann'][ds]
        for j, arch in enumerate(archs):
            ax = axes[i][j]
            for rule in RULES:
                pts = get_curve(ds, arch, rule)
                ax.plot([p['T'] for p in pts], [p['acc'] for p in pts], 'o-',
                        lw=1.8, ms=4.5, color=COLORS[rule], label=LABELS[rule])
            ax.axhline(ann_accs[arch], ls='--', color='#222222', lw=1.1, label='ANN ref')
            ax.axhline(0.99 * ann_accs[arch], ls=':', color='#2ca02c', lw=1.2, label='99% ANN target')
            ax.set_xscale('log', base=2)
            ax.set_xticks(t_list)
            ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
            ax.set_xlabel('Timesteps T (steps)')
            ax.set_ylabel('Test Accuracy (%)')
            ax.set_title(f'{ARCH_TITLES[arch]} - {DS_TITLES[ds]}')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='lower right')
    fig.suptitle('Accuracy vs. Timesteps (Full 10k Test Set, T = 4..512)', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(PIPE_DIR, 'fig_acc_vs_T.png'), dpi=200)
    plt.close(fig)

    # ── Figure 2: Accuracy vs Energy Proxy (Pareto Front) ─────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for i, ds in enumerate(datasets):
        ann_accs = res['ann'][ds]
        for j, arch in enumerate(archs):
            ax = axes[i][j]
            for rule in RULES:
                pts = get_curve(ds, arch, rule)
                ax.plot([p['spikes_per_img'] for p in pts], [p['acc'] for p in pts], 'o-',
                        lw=1.8, ms=4.5, color=COLORS[rule], label=LABELS[rule])
                if rule == 'lsq':
                    for p in pts:
                        if p['T'] in (4, 16, 64, 256):
                            dy = 5 if p['T'] in (64, 256) else 4
                            dx = -8 if p['T'] in (64, 256) else 4
                            ax.annotate(f'T={p["T"]}', (p['spikes_per_img'], p['acc']),
                                        fontsize=7, color=COLORS['lsq'],
                                        xytext=(dx, dy), textcoords='offset points')
                elif rule == 'p999':
                    for p in pts:
                        if p['T'] in (4, 16, 128):
                            ax.annotate(f'T={p["T"]}', (p['spikes_per_img'], p['acc']),
                                        fontsize=7, color=COLORS['p999'],
                                        xytext=(4, -10), textcoords='offset points')
            ax.axhline(0.99 * ann_accs[arch], ls=':', color='#2ca02c', lw=1.2, label='99% ANN target')
            ax.set_xscale('log')
            ax.set_xlabel('Spikes per Image (count, energy proxy)')
            ax.set_ylabel('Test Accuracy (%)')
            ax.set_title(f'{ARCH_TITLES[arch]} - {DS_TITLES[ds]}')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc='lower right')
    fig.suptitle('Accuracy vs. Energy Proxy (Upper-Left = Better)', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(PIPE_DIR, 'fig_acc_vs_spikes.png'), dpi=200)
    plt.close(fig)

    # ── Figure 3: Spikes per Image at Matched Accuracy (T99) ──────────────────
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    short_lbl = {'max': 'max-norm', 'p999': 'p99.9\n(RobustNorm)', 'lsq': 'lsq\n(ours)'}
    for i, ds in enumerate(datasets):
        for j, arch in enumerate(archs):
            ax = axes[i][j]
            vals, xlabels, cols = [], [], []
            for rule in RULES:
                c = res['models'][ds]['rules'][f'{arch}/{rule}']
                v = c['spikes_at_t99'] or 0.0
                vals.append(v / 1e6)
                xlabels.append(f'{short_lbl[rule]}\n(T99={c["t99"]})')
                cols.append(COLORS[rule])
            bars = ax.bar(xlabels, vals, color=cols, width=0.58)
            ymax = max(vals) * 1.18 if vals else 1.0
            ax.set_ylim(0, ymax)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + ymax * 0.02,
                        f'{v:.2f}M', ha='center', va='bottom', fontsize=9)
            ax.set_xlabel('Threshold Rule & Matched-Accuracy Latency (T99)')
            ax.set_ylabel('Spikes per Image at T99 (millions)')
            ax.set_title(f'{ARCH_TITLES[arch]} - {DS_TITLES[ds]}')
            ax.grid(alpha=0.3, axis='y')
    fig.suptitle('Energy Cost at Matched Accuracy (99% of ANN Full-Test Accuracy)', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(PIPE_DIR, 'fig_spikes_at_t99.png'), dpi=200)
    plt.close(fig)

    print('Regenerated fig_acc_vs_T.png, fig_acc_vs_spikes.png, fig_spikes_at_t99.png')


if __name__ == '__main__':
    main()
