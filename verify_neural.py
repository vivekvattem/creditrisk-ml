"""Independently reload a local checkpoint and verify validation-only predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import train_test_split

from train import SEED, engineer, load_data, load_neural


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    result = json.loads((args.run / 'results.json').read_text())
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == result['run']['data_sha256']
    assert not result['test_evaluated'] and 'test' not in result
    X, y = load_data(args.data)
    X = engineer(X)
    _, rest_x, _, rest_y = train_test_split(X, y, test_size=.30, stratify=y, random_state=SEED)
    val_x, _, val_y, _ = train_test_split(rest_x, rest_y, test_size=.5, stratify=rest_y, random_state=SEED)
    # Never fit anything here; use the training run's persisted preprocessor.
    prep = joblib.load(args.run / 'preprocessor.joblib')
    values = torch.as_tensor(prep.transform(val_x), dtype=torch.float32)
    torch.set_num_threads(2)
    model, checkpoint = load_neural(args.run / 'pytorch_model.pt', 'cpu')
    with torch.no_grad():
        logits = model(values).squeeze(1)
        scores = torch.sigmoid(logits).numpy()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.as_tensor(val_y.to_numpy(), dtype=torch.float32)).item()
    expected = np.load(args.run / 'validation_scores.npy')
    np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(loss, checkpoint['best_val_loss'], rtol=1e-6, atol=1e-7)
    measured = {'average_precision': float(average_precision_score(val_y, scores)),
                'brier_score': float(brier_score_loss(val_y, scores))}
    for name, value in measured.items():
        np.testing.assert_allclose(value, result['validation']['pytorch_mlp'][name], rtol=1e-6, atol=1e-7)
    verification = {
        'passed': True, 'device': 'cpu', 'validation_rows': len(scores),
        'best_epoch': checkpoint['best_epoch'], 'reloaded_val_loss': loss,
        'max_abs_prediction_difference': float(np.max(np.abs(scores - expected))),
        'rtol': 1e-6, 'atol': 1e-7, 'validation_metrics': measured,
        'test_evaluated': False,
        'checkpoint_sha256': hashlib.sha256((args.run / 'pytorch_model.pt').read_bytes()).hexdigest(),
        'preprocessor_sha256': hashlib.sha256((args.run / 'preprocessor.joblib').read_bytes()).hexdigest(),
        'validation_index_sha256': hashlib.sha256(val_x.index.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
    }
    (args.run / 'checkpoint_verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
