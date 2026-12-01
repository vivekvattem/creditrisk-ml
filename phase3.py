"""Exploratory development-only ablation, grouped evaluation and diagnostics."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from train import FEATURE_COLUMNS, SEED, classical_models, engineer, load_data, preprocessing, train_neural

THRESHOLDS = [0.20, 0.30, 0.50]


def feature_groups(X):
    """Exact equality of the 23 original inputs; target, ID and index are ignored."""
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(X[FEATURE_COLUMNS]), sort=False)
    return pd.Series(codes, index=X.index, name='feature_group')


def original_partitions(X, y):
    train, rest = train_test_split(X.index.to_numpy(), test_size=.30, stratify=y, random_state=SEED)
    val, excluded = train_test_split(rest, test_size=.5, stratify=y.loc[rest], random_state=SEED)
    return train, val, excluded


def group_holdout(X, groups, fraction, seed):
    fit, val = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(X, groups=groups.loc[X.index]))
    fit, val = X.index.to_numpy()[fit], X.index.to_numpy()[val]
    if set(groups.loc[fit]) & set(groups.loc[val]):
        raise AssertionError('Feature groups overlap across partitions')
    return fit, val


def duplicate_audit(X, y, train, val):
    groups = feature_groups(X)
    stats = pd.DataFrame({'group': groups, 'label': y}).groupby('group').label.agg(['size', 'nunique'])
    repeated = stats['size'] > 1
    shared = set(groups.loc[train]) & set(groups.loc[val])
    shared_stats = stats.loc[sorted(shared)]
    return {
        'scope': 'original training + validation only; original test rows excluded',
        'feature_columns': FEATURE_COLUMNS, 'rows': len(X), 'distinct_patterns': len(stats),
        'repeated_patterns': int(repeated.sum()),
        'rows_in_repeated_patterns': int(stats.loc[repeated, 'size'].sum()),
        'duplicate_rows_beyond_first': int((stats['size'] - 1).sum()),
        'repeated_patterns_same_label': int((repeated & stats['nunique'].eq(1)).sum()),
        'repeated_patterns_conflicting_labels': int((stats['nunique'] > 1).sum()),
        'shared_patterns': len(shared),
        'training_rows_in_shared_patterns': int(groups.loc[train].isin(shared).sum()),
        'validation_rows_in_shared_patterns': int(groups.loc[val].isin(shared).sum()),
        'shared_patterns_same_label': int(shared_stats['nunique'].eq(1).sum()),
        'shared_patterns_conflicting_labels': int(shared_stats['nunique'].gt(1).sum()),
        'shared_pattern_label_counts': [
            {'pattern_number': i + 1, 'training_rows': int((groups.loc[train] == group).sum()),
             'validation_rows': int((groups.loc[val] == group).sum()),
             'non_defaults': int(((groups == group) & y.eq(0)).sum()),
             'defaults': int(((groups == group) & y.eq(1)).sum())}
            for i, group in enumerate(sorted(shared))],
    }


def probability_metrics(y, scores):
    return {'average_precision': float(average_precision_score(y, scores)),
            'brier_score': float(brier_score_loss(y, scores))}


def reliability_bins(y, scores, bins=10):
    y, scores = np.asarray(y), np.asarray(scores)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Expected finite probabilities between zero and one')
    ids = np.minimum((scores * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = ids == i
        rows.append({'bin': i, 'lower': i / bins, 'upper': (i + 1) / bins,
                     'count': int(mask.sum()),
                     'mean_probability': float(scores[mask].mean()) if mask.any() else None,
                     'observed_default_rate': float(y[mask].mean()) if mask.any() else None})
    return rows


def threshold_row(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'threshold': float(threshold), 'rows': len(y),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'flagged_accounts': int(pred.sum()), 'flagged_fraction': float(pred.mean()),
            'true_negatives': int(tn), 'false_positives': int(fp),
            'false_negatives': int(fn), 'true_positives': int(tp)}


def error_summary(X, y, scores, threshold=.30):
    y, scores = np.asarray(y), np.asarray(scores)
    pred = scores >= threshold
    masks = {'true_negative': ~pred & (y == 0), 'false_positive': pred & (y == 0),
             'false_negative': ~pred & (y == 1), 'true_positive': pred & (y == 1)}
    outcomes = []
    for name, mask in masks.items():
        outcomes.append({'outcome': name, 'rows': int(mask.sum()),
                         'mean_probability': float(scores[mask].mean()) if mask.any() else None,
                         'recent_delay_fraction': float(X.loc[mask, 'PAY_0'].ge(1).mean()) if mask.any() else None,
                         'median_limit_bal': float(X.loc[mask, 'LIMIT_BAL'].median()) if mask.any() else None})
    segments = []
    for name, mask in [('recent_delay', X.PAY_0.ge(1).to_numpy()), ('no_recent_delay', X.PAY_0.lt(1).to_numpy())]:
        if mask.any():
            row = threshold_row(y[mask], scores[mask], threshold)
            row.update(segment=name, observed_default_rate=float(y[mask].mean()))
            segments.append(row)
    return {'threshold': threshold, 'outcomes': outcomes, 'by_latest_delay': segments,
            'high_confidence_false_negatives_below_0_1': int(((y == 1) & (scores < .1)).sum()),
            'high_confidence_false_positives_at_least_0_8': int(((y == 0) & (scores >= .8)).sum()),
            'interpretation': 'Descriptive validation associations, not causal explanations or fairness certification.'}


def log_odds(scores):
    scores = np.clip(np.asarray(scores), 1e-6, 1 - 1e-6)
    return np.log(scores / (1 - scores)).reshape(-1, 1)


def sigmoid_calibrate(cal_scores, cal_y, evaluation_scores):
    """Only calibration labels are accepted; evaluation labels cannot be fitted."""
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    calibrator.fit(log_odds(cal_scores), cal_y)
    return calibrator.predict_proba(log_odds(evaluation_scores))[:, 1], calibrator


def run_variant(X, y, train, val, engineered, output, epochs):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    data = engineer(X) if engineered else X
    prep = preprocessing(data.loc[train])
    tr, va = prep.fit_transform(data.loc[train]), prep.transform(data.loc[val])
    joblib.dump(prep, output / 'preprocessor.joblib')
    predictions, measured = {}, {}
    for name, model in classical_models().items():
        model_started = time.perf_counter()
        model.fit(tr, y.loc[train])
        scores = model.predict_proba(va)[:, 1]
        predictions[name] = scores
        measured[name] = {**probability_metrics(y.loc[val], scores), 'seconds': time.perf_counter() - model_started}
    neural_started = time.perf_counter()
    scores, predict, _, info = train_neural(tr, y.loc[train].to_numpy(), va,
                                         y.loc[val].to_numpy(), epochs, output, 'cpu')
    predictions['pytorch_mlp'] = scores
    measured['pytorch_mlp'] = {**probability_metrics(y.loc[val], scores),
                               'seconds': time.perf_counter() - neural_started,
                               'completed_epochs': info['completed_epochs'], 'best_epoch': info['best_epoch']}
    np.savez_compressed(output / 'validation_predictions.npz', labels=y.loc[val].to_numpy(), **predictions)
    result = {'engineered': engineered, 'raw_features': data.shape[1],
              'transformed_features': tr.shape[1], 'validation': measured,
              'neural_training': info, 'seconds': time.perf_counter() - started}
    (output / 'results.json').write_text(json.dumps(result, indent=2))
    del predict, tr, va, prep, model
    gc.collect()
    return result, predictions


def calibration_experiment(X, y, train, val, groups, output):
    started = time.perf_counter()
    fit, cal = group_holdout(X.loc[train], groups, .2, SEED + 1)
    for a, b in [(fit, cal), (fit, val), (cal, val)]:
        assert not set(groups.loc[a]) & set(groups.loc[b])
    data = engineer(X)
    prep = preprocessing(data.loc[fit])
    tr = prep.fit_transform(data.loc[fit])
    model = classical_models()['random_forest']
    model.fit(tr, y.loc[fit])
    cal_scores = model.predict_proba(prep.transform(data.loc[cal]))[:, 1]
    raw = model.predict_proba(prep.transform(data.loc[val]))[:, 1]
    calibrated, calibrator = sigmoid_calibrate(cal_scores, y.loc[cal], raw)
    joblib.dump({'preprocessor': prep, 'forest': model, 'calibrator': calibrator}, output / 'calibration_models.joblib')
    np.savez_compressed(output / 'calibration_predictions.npz', labels=y.loc[val].to_numpy(), uncalibrated=raw, sigmoid=calibrated)
    return {'method': 'logistic sigmoid on clipped log odds; C=1, epsilon=1e-6', 'split_seed': SEED + 1,
            'partitions': {name: {'rows': len(idx), 'positive_rate': float(y.loc[idx].mean())}
                           for name, idx in [('model_fit', fit), ('calibration', cal), ('validation', val)]},
            'pairwise_shared_groups': 0, 'sigmoid_slope': float(calibrator.coef_[0, 0]),
            'sigmoid_intercept': float(calibrator.intercept_[0]),
            'validation': {name: probability_metrics(y.loc[val], scores) for name, scores in [('uncalibrated', raw), ('sigmoid', calibrated)]},
            'reliability': {name: reliability_bins(y.loc[val], scores) for name, scores in [('uncalibrated', raw), ('sigmoid', calibrated)]},
            'seconds': time.perf_counter() - started,
            'caveat': 'Both versions use the same smaller model-fit subset; compare within this pair, not against a forest fitted on all outer training rows.'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--output', type=Path, default=Path('results/phase3'))
    ap.add_argument('--epochs', type=int, default=30)
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error('--epochs must be at least 1')
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    X, y = load_data(args.data)
    original_train, original_val, excluded = original_partitions(X, y)
    dev = np.sort(np.concatenate([original_train, original_val]))
    X, y = X.loc[dev], y.loc[dev]  # Original test records are dropped before analysis.
    assert not set(X.index) & set(excluded)
    groups = feature_groups(X)
    grouped_train, grouped_val = group_holdout(X, groups, 3 / 17, SEED)
    splits = {'ordinary': (original_train, original_val), 'grouped': (grouped_train, grouped_val)}
    result = {'evaluation_status': 'Exploratory reused development data; no independent final evaluation.',
              'test_evaluated': False, 'excluded_original_test_rows': len(excluded),
              'group_definition': {'columns': FEATURE_COLUMNS, 'method': 'Exact pandas MultiIndex factorization; no target, ID or row index.'},
              'duplicates': duplicate_audit(X, y, original_train, original_val),
              'splits': {}, 'experiments': {}, 'reliability': {}, 'thresholds': []}
    for split_name, (train, val) in splits.items():
        assert not (set(train) | set(val)) & set(excluded)
        assert not set(train) & set(val)
        result['splits'][split_name] = {
            'strategy': 'original stratified row split' if split_name == 'ordinary' else 'GroupShuffleSplit; holdout fraction 3/17 of groups',
            'seed': SEED, 'shared_feature_groups': len(set(groups.loc[train]) & set(groups.loc[val])),
            'training_rows': len(train), 'validation_rows': len(val),
            'training_positive_rate': float(y.loc[train].mean()), 'validation_positive_rate': float(y.loc[val].mean()),
            'train_index_sha256': hashlib.sha256(np.asarray(train, dtype=np.int64).tobytes()).hexdigest(),
            'validation_index_sha256': hashlib.sha256(np.asarray(val, dtype=np.int64).tobytes()).hexdigest()}
        np.savez_compressed(args.output / f'{split_name}_indices.npz', training=train, validation=val)
        for engineered in (False, True):
            key = f'{split_name}_{"engineered" if engineered else "original"}'
            print(f'Running {key}: train={len(train)}, validation={len(val)}', flush=True)
            measured, predictions = run_variant(X, y, train, val, engineered, args.output / key, args.epochs)
            result['experiments'][key] = measured
            if engineered:
                result['reliability'][split_name] = {name: reliability_bins(y.loc[val], scores) for name, scores in predictions.items()}
                for name in ['random_forest', 'pytorch_mlp']:
                    for threshold in THRESHOLDS:
                        result['thresholds'].append({'split': split_name, 'model': name,
                            **threshold_row(y.loc[val], predictions[name], threshold)})
                if split_name == 'grouped':
                    result['error_analysis'] = error_summary(X.loc[val], y.loc[val], predictions['random_forest'])
        # Crash-safe partial progress; never presents itself as completed results.
        (args.output / 'progress.json').write_text(json.dumps(result, indent=2))
    result['calibration'] = calibration_experiment(X, y, grouped_train, grouped_val, groups, args.output)
    pd.DataFrame(result['thresholds']).to_csv(args.output / 'thresholds.csv', index=False)
    pd.DataFrame(result['error_analysis']['outcomes']).to_csv(args.output / 'error_outcomes.csv', index=False)
    pd.DataFrame(result['error_analysis']['by_latest_delay']).to_csv(args.output / 'error_segments.csv', index=False)
    result['run'] = {'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                     'seed': SEED, 'device': 'cpu', 'epochs_cap': args.epochs,
                     'python': platform.python_version(), 'platform': platform.platform(),
                     'arguments': {'data': str(args.data), 'output': str(args.output), 'epochs': args.epochs},
                     'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'torch', 'joblib', 'matplotlib']},
                     'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
                     'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(__file__).with_name('train.py')]},
                     'total_seconds_after_imports': time.perf_counter() - started}
    (args.output / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'splits': result['splits'], 'duplicates': result['duplicates'],
                      'calibration': result['calibration'], 'seconds': result['run']['total_seconds_after_imports']}, indent=2))


if __name__ == '__main__':
    main()
