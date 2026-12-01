"""Train and evaluate CreditRisk ML on UCI's default-of-credit-card dataset."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CATEGORICAL = ['SEX', 'EDUCATION', 'MARRIAGE']
TARGETS = ['default.payment.next.month', 'default payment next month', 'default_payment_next_month', 'Y']
FEATURE_COLUMNS = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0'] + [f'PAY_{i}' for i in range(2, 7)] + [f'{p}_AMT{i}' for p in ('BILL', 'PAY') for i in range(1, 7)]
DEMONSTRATION_THRESHOLD = 0.30


def classical_models():
    """Shared fixed baseline settings for training and sensitivity experiments."""
    return {'majority': DummyClassifier(strategy='prior'),
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=SEED),
            'random_forest': RandomForestClassifier(n_estimators=150, min_samples_leaf=5, n_jobs=2, random_state=SEED)}


def write_inference_manifest(output, include_torch):
    """Bind the retained inference models to this run's fitted preprocessing."""
    output = Path(output)
    result = json.loads((output / 'results.json').read_text())
    def artifact(name):
        return {'file': name, 'sha256': hashlib.sha256((output / name).read_bytes()).hexdigest()}
    models = {'random_forest': artifact('random_forest.joblib')}
    if include_torch:
        models['pytorch_mlp'] = artifact('pytorch_model.pt')
    manifest = {
        'format_version': 1, 'raw_feature_columns': FEATURE_COLUMNS,
        'feature_engineering': 'four_features_v1', 'transformed_features': result['run']['transformed_features'],
        'preprocessor': artifact('preprocessor.joblib'), 'models': models,
        'default_model': 'random_forest', 'threshold': DEMONSTRATION_THRESHOLD,
        'prediction_rule': '1 if default_score >= threshold else 0',
        'threshold_purpose': 'Fixed educational scenario; not the validation-F1 threshold or a lending policy.',
        'calibration': 'none; scores are not established calibrated probabilities',
        'seed': result['seed'], 'packages': result['run']['packages'],
        'data_sha256': result['run']['data_sha256'], 'training_results': artifact('results.json'),
        'evaluation_status': result['evaluation_status'],
    }
    (output / 'inference_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def load_data(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Download the UCI dataset as described in README.md.')
    if path.suffix.lower() in ('.xls', '.xlsx'):
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)
        # Some exports retain the original descriptive first row.
        if not any(c in df.columns for c in TARGETS):
            df = pd.read_csv(path, header=1)
    target = next((c for c in TARGETS if c in df.columns), None)
    if target is None:
        raise ValueError(f'Cannot find target column. Columns: {list(df.columns)}')
    y = pd.to_numeric(df.pop(target), errors='raise')
    if set(y.unique()) != {0, 1}:
        raise ValueError('Expected binary target labels 0 and 1.')
    y = y.astype(int)
    df = df.drop(columns=['ID', 'id'], errors='ignore')
    required = FEATURE_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f'Missing required UCI columns: {missing}')
    return df[required].apply(pd.to_numeric, errors='raise'), y


def engineer(df):
    """Use only values present in the supplied snapshot; invalid denominators become missing."""
    out = df.copy()
    limit = out['LIMIT_BAL'].where(out['LIMIT_BAL'] > 0)
    out['bill_to_limit'] = out['BILL_AMT1'] / limit
    bill = out['BILL_AMT1'].where(out['BILL_AMT1'] > 0)
    out['payment_to_bill'] = out['PAY_AMT1'] / bill
    pay_cols = ['PAY_0'] + [f'PAY_{i}' for i in range(2,7)]
    # UCI status >= 1 represents at least one month of payment delay.
    out['delayed_months'] = out[pay_cols].ge(1).sum(axis=1)
    out['bill_change_1_to_6'] = out['BILL_AMT1'] - out['BILL_AMT6']
    return out.replace([np.inf, -np.inf], np.nan)


def preprocessing(X):
    numerical = [c for c in X.columns if c not in CATEGORICAL]
    return ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), numerical),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL),
    ], sparse_threshold=0)


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {'average_precision': float(average_precision_score(y, scores)),
            'roc_auc': float(roc_auc_score(y, scores)),
            'brier_score': float(brier_score_loss(y, scores)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            'classification_report': classification_report(y, pred, zero_division=0, output_dict=True)}


def find_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)]) if len(thresholds) else 0.5


def build_mlp(input_dim):
    """Single architecture definition shared by training and checkpoint loading."""
    from torch import nn
    return nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))


def load_neural(path, device_name='cpu'):
    """Load our local inference checkpoint; optimizer state is not saved."""
    import torch
    checkpoint = torch.load(path, map_location=device_name, weights_only=True)
    model = build_mlp(checkpoint['input_dim']).to(device_name)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


def train_neural(X_train, y_train, X_val, y_val, epochs, output, device_name='cpu'):
    if epochs < 1:
        raise ValueError('epochs must be at least 1')
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit('PyTorch is not installed. Install dependencies from requirements.txt or use --skip-torch.') from exc
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    device = torch.device(device_name)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = build_mlp(X_train.shape[1]).to(device)
    loader = DataLoader(TensorDataset(torch.as_tensor(X_train, dtype=torch.float32), torch.as_tensor(y_train, dtype=torch.float32)), batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    val_x = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    val_y = torch.as_tensor(y_val, dtype=torch.float32, device=device)
    criterion, optimizer = nn.BCEWithLogitsLoss(), torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    best_loss, best_state, stale, history = float('inf'), None, 0, []
    best_epoch, patience, min_delta = 0, 5, 1e-5
    training_started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(1), yb)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f'Non-finite training loss at epoch {epoch + 1}; check inputs and gradients.')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_x).squeeze(1), val_y).item()
        if not np.isfinite(val_loss):
            raise RuntimeError(f'Non-finite validation loss at epoch {epoch + 1}; check inputs and weights.')
        history.append({'epoch': epoch + 1, 'train_loss': total / len(X_train), 'val_loss': val_loss})
        print(f'Epoch {epoch + 1}: train loss={history[-1]["train_loss"]:.5f}, validation loss={val_loss:.5f}', flush=True)
        if val_loss < best_loss - min_delta:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
            best_epoch = epoch + 1
        else:
            stale += 1
            if stale >= patience:
                break
    training_seconds = time.perf_counter() - training_started
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_scores = torch.sigmoid(model(val_x).squeeze(1)).cpu().numpy()
    settings = {'hidden_dims': [64, 32], 'dropout': 0.2, 'batch_size': 256,
                'optimizer': 'Adam', 'learning_rate': 0.001, 'weight_decay': 1e-4,
                'loss': 'BCEWithLogitsLoss', 'patience': patience, 'min_delta': min_delta,
                'max_epochs': epochs, 'cpu_threads': 2, 'seed': SEED}
    checkpoint_path = output / 'pytorch_model.pt'
    torch.save({'state_dict': {k: v.cpu() for k, v in best_state.items()},
                'input_dim': X_train.shape[1], 'best_epoch': best_epoch,
                'best_val_loss': best_loss, 'settings': settings}, checkpoint_path)
    pd.DataFrame(history).to_csv(output / 'training_history.csv', index=False)
    np.save(output / 'validation_scores.npy', val_scores)
    reloaded, _ = load_neural(checkpoint_path, device_name)
    with torch.no_grad():
        reloaded_scores = torch.sigmoid(reloaded(val_x).squeeze(1)).cpu().numpy()
    rtol, atol = 1e-6, 1e-7
    np.testing.assert_allclose(reloaded_scores, val_scores, rtol=rtol, atol=atol)
    summary = {'device': str(device), 'input_dim': X_train.shape[1],
               'parameter_count': sum(p.numel() for p in model.parameters()),
               'completed_epochs': len(history), 'best_epoch': best_epoch,
               'best_val_loss': best_loss, 'training_seconds': training_seconds,
               'stop_reason': 'early_stopping' if stale >= patience else 'max_epochs',
               'settings': settings,
               'checkpoint_verification': {'passed': True, 'rtol': rtol, 'atol': atol,
                   'validation_rows': len(val_scores),
                   'max_abs_difference': float(np.max(np.abs(reloaded_scores - val_scores)))}}
    (output / 'neural_training.json').write_text(json.dumps(summary, indent=2))
    def predict(x):
        with torch.no_grad():
            return torch.sigmoid(model(torch.as_tensor(x, dtype=torch.float32, device=device)).squeeze(1)).cpu().numpy()
    return val_scores, predict, str(device), summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True, help='Path to UCI Excel or CSV file')
    ap.add_argument('--output', default='artifacts')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--skip-torch', action='store_true', help='Run classical baselines only')
    ap.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu', help='PyTorch device; CPU is the default')
    ap.add_argument('--evaluate-test', action='store_true', help='Also evaluate the selected model on the previously inspected, exploratory test partition')
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error('--epochs must be at least 1')
    started = time.perf_counter()
    np.random.seed(SEED); random.seed(SEED)
    output = Path(args.output)
    if (output / 'results.json').exists():
        ap.error('Output already contains a completed run; choose a new --output directory.')
    output.mkdir(parents=True, exist_ok=True)
    X, y = load_data(args.data)
    X = engineer(X)
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=.5, stratify=y_rest, random_state=SEED)
    prep = preprocessing(X_train)
    tr, val = prep.fit_transform(X_train), prep.transform(X_val)
    joblib.dump(prep, output / 'preprocessor.joblib')
    models = classical_models()
    candidates, validation, timings = {}, {}, {}
    for name, model in models.items():
        model_started = time.perf_counter()
        print(f'Training {name} on {len(y_train):,} rows...', flush=True)
        model.fit(tr, y_train)
        scores = model.predict_proba(val)[:, 1]
        candidates[name] = (scores, lambda x, m=model: m.predict_proba(x)[:, 1])
        joblib.dump(model, output / f'{name}.joblib')
        timings[name] = time.perf_counter() - model_started
    device, neural_summary = None, None
    if not args.skip_torch:
        model_started = time.perf_counter()
        scores, predict, device, neural_summary = train_neural(tr, y_train.to_numpy(), val, y_val.to_numpy(), args.epochs, output, args.device)
        timings['pytorch_mlp'] = time.perf_counter() - model_started
        candidates['pytorch_mlp'] = (scores, predict)
        print(f'PyTorch training device: {device}')
    for name, (scores, _) in candidates.items():
        validation[name] = {'average_precision': float(average_precision_score(y_val, scores)), 'brier_score': float(brier_score_loss(y_val, scores))}
    np.savez_compressed(output / 'validation_predictions.npz', labels=y_val.to_numpy(),
                        **{name: scores for name, (scores, _) in candidates.items()})
    winner = max(validation, key=lambda k: validation[k]['average_precision'])
    threshold = find_threshold(y_val, candidates[winner][0])
    results = {'seed': SEED, 'counts': {'train': len(y_train), 'validation': len(y_val), 'test': len(y_test)},
               'positive_rate': {'train': float(y_train.mean()), 'validation': float(y_val.mean()), 'test': float(y_test.mean())},
               'validation': validation, 'selection_metric': 'validation average precision', 'selected_model': winner,
               'threshold_selection': 'validation F1', 'threshold': threshold,
               'evaluation_status': 'Validation guides development; the seed-42 test partition was previously inspected and is exploratory, not an independent final benchmark.',
               'test_evaluated': args.evaluate_test}
    if neural_summary is not None:
        results['neural_training'] = neural_summary
    if args.evaluate_test:
        test_scores = candidates[winner][1](prep.transform(X_test))
        results['test'] = metrics(y_test, test_scores, threshold)
    results['run'] = {
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'platform': platform.platform(),
        'packages': {name: importlib.metadata.version(name) for name in
                     ['numpy', 'pandas', 'scikit-learn', 'joblib'] + ([] if args.skip_torch else ['torch'])},
        'arguments': vars(args), 'pytorch_device': device,
        'data_sha256': hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_features': X.shape[1], 'transformed_features': tr.shape[1],
        'model_seconds': timings, 'total_seconds': time.perf_counter() - started,
    }
    (output / 'results.json').write_text(json.dumps(results, indent=2))
    write_inference_manifest(output, include_torch=not args.skip_torch)
    print(json.dumps(results, indent=2))

if __name__ == '__main__':
    main()
