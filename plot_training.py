"""Plot recorded training/validation BCE losses without loading any dataset."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path, help='Completed training output directory')
    args = parser.parse_args()
    # Keep Matplotlib's cache writable and local to the chosen run directory.
    os.environ.setdefault('MPLCONFIGDIR', str((args.run / '.matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    history = pd.read_csv(args.run / 'training_history.csv')
    result = json.loads((args.run / 'results.json').read_text())
    info = result['neural_training']
    fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
    ax.plot(history.epoch, history.train_loss, color='#1864ab', marker='o',
            markersize=3, linewidth=2, label='Training (dropout on; batch average)')
    ax.plot(history.epoch, history.val_loss, color='#c45112', marker='o',
            markersize=3, linewidth=2, label='Validation (dropout off)')
    ax.axvline(info['best_epoch'], color='#555555', linestyle='--', linewidth=1,
               label=f'Saved epoch {info["best_epoch"]} (BCE {info["best_val_loss"]:.4f})')
    ax.scatter([info['best_epoch']], [info['best_val_loss']], color='#c45112',
               s=70, facecolors='white', linewidths=2, zorder=5)
    ax.set(xlabel='Epoch', ylabel='Binary cross-entropy loss (lower is better)',
           title=f'CreditRisk ML — {info["device"].upper()} training\n'
                 f'{result["counts"]["train"]:,} training / {result["counts"]["validation"]:,} validation rows; seed {result["seed"]}')
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    ax.text(0, -0.17, 'Training loss uses changing weights during each epoch; validation uses the final epoch weights.\n'
            'Validation guides model development and may be optimistic. No test-set evaluation.',
            transform=ax.transAxes, fontsize=8, color='#444444', va='top')
    for suffix in ('png', 'svg'):
        path = args.run / f'loss_curve.{suffix}'
        fig.savefig(path, dpi=160, bbox_inches='tight')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
