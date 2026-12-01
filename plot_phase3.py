"""Render exploratory probability, PR and confusion diagnostics from saved results."""
import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, default=Path('results/phase3'))
    args = ap.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str((args.run / '.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import precision_recall_curve

    result = json.loads((args.run / 'results.json').read_text())
    names = {'majority': 'Constant prior', 'logistic_regression': 'Logistic',
             'random_forest': 'Forest', 'pytorch_mlp': 'MLP'}
    colors = {'majority': '#777777', 'logistic_regression': '#2b8a3e',
              'random_forest': '#1864ab', 'pytorch_mlp': '#c45112'}

    def finish(fig, name):
        fig.text(.5, .005, 'Exploratory development data only. Reused validation; no temporal/external validation or test scoring.',
                 ha='center', fontsize=9, color='#444444')
        for extension in ('png', 'svg'):
            path = args.run / f'{name}.{extension}'
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(path)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for split, ax in zip(['ordinary', 'grouped'], axes[0]):
        ax.plot([0, 1], [0, 1], '--', color='#777777', label='Ideal reliability')
        for model, rows in result['reliability'][split].items():
            rows = [r for r in rows if r['count']]
            brier = result['experiments'][f'{split}_engineered']['validation'][model]['brier_score']
            ax.plot([r['mean_probability'] for r in rows], [r['observed_default_rate'] for r in rows],
                    'o-', color=colors[model], markersize=4, label=f'{names[model]} (Brier {brier:.4f})')
        ax.set(title=f'{split.title()} split: engineered features', xlabel='Mean predicted probability',
               ylabel='Observed default fraction', xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=.2)
    ax = axes[1, 0]
    ax.plot([0, 1], [0, 1], '--', color='#777777')
    for model, color in [('uncalibrated', '#1864ab'), ('sigmoid', '#c45112')]:
        rows = [r for r in result['calibration']['reliability'][model] if r['count']]
        brier = result['calibration']['validation'][model]['brier_score']
        ax.plot([r['mean_probability'] for r in rows], [r['observed_default_rate'] for r in rows],
                'o-', color=color, label=f'{model.title()} (Brier {brier:.4f})')
    ax.set(title='Separate calibration experiment: same fitted forest', xlabel='Mean predicted probability',
           ylabel='Observed default fraction', xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.2)
    ax = axes[1, 1]
    with np.load(args.run / 'calibration_predictions.npz') as data:
        for model, color in [('uncalibrated', '#1864ab'), ('sigmoid', '#c45112')]:
            ax.hist(data[model], bins=np.linspace(0, 1, 11), histtype='step',
                    linewidth=2, color=color, label=model.title())
    ax.set(title='Support for calibration analysis (validation rows)', xlabel='Predicted probability', ylabel='Accounts per bin')
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.suptitle('CreditRisk ML: exploratory reliability (10 fixed equal-width bins)\nSparse bins are uncertain; curves alone do not prove calibration.', fontsize=13)
    fig.tight_layout(rect=(0, .035, 1, .93))
    finish(fig, 'reliability')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for split, ax in zip(['ordinary', 'grouped'], axes):
        with np.load(args.run / f'{split}_engineered/validation_predictions.npz') as data:
            for model in ['logistic_regression', 'random_forest', 'pytorch_mlp']:
                precision, recall, _ = precision_recall_curve(data['labels'], data[model])
                ap_value = result['experiments'][f'{split}_engineered']['validation'][model]['average_precision']
                ax.step(recall, precision, where='post', color=colors[model], label=f'{names[model]} (AP {ap_value:.4f})')
            ax.axhline(data['labels'].mean(), color='#777777', linestyle='--', label='Default prevalence')
        ax.set(title=f'{split.title()} split: engineered features', xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
        ax.grid(alpha=.2)
        ax.legend(fontsize=9, frameon=False)
    fig.suptitle('CreditRisk ML: exploratory precision–recall curves', fontsize=13)
    fig.tight_layout(rect=(0, .04, 1, .94))
    finish(fig, 'precision_recall')

    selected = [next(r for r in result['thresholds'] if r['split'] == split and r['model'] == 'random_forest' and r['threshold'] == .3)
                for split in ['ordinary', 'grouped']]
    vmax = max(max(r[k] for k in ['true_negatives', 'false_positives', 'false_negatives', 'true_positives']) for r in selected)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for split, row, ax in zip(['ordinary', 'grouped'], selected, axes):
        values = np.array([[row['true_negatives'], row['false_positives']], [row['false_negatives'], row['true_positives']]])
        ax.imshow(values, cmap='Blues', vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{[["TN", "FP"], ["FN", "TP"]][i][j]}\n{values[i, j]:,}',
                        ha='center', va='center', fontsize=16, color='white' if values[i, j] > vmax / 2 else 'black')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Not flagged', 'Flagged'],
               yticklabels=['No default', 'Default'], xlabel='Predicted review flag', ylabel='Observed outcome',
               title=f'{split.title()} forest: threshold 0.30\n{row["flagged_accounts"]:,}/{row["rows"]:,} accounts flagged')
    fig.suptitle('Educational account-review scenario; not a lending policy', fontsize=13)
    fig.tight_layout(rect=(0, .04, 1, .91))
    finish(fig, 'confusion_matrix')


if __name__ == '__main__':
    main()
