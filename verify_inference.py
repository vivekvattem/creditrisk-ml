"""Compare packaged CSV inference with saved validation scores; never score test rows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from phase3 import original_partitions
from predict import score_csv
from train import load_data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True)
    args = ap.parse_args()
    result = json.loads((args.run / 'results.json').read_text())
    manifest = json.loads((args.run / 'inference_manifest.json').read_text())
    if result['test_evaluated'] or 'test' in result:
        ap.error('Use a validation-only packaged training run for this check.')
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != result['run']['data_sha256']:
        ap.error('Dataset checksum differs from the training run.')
    X, y = load_data(args.data)
    _, val, excluded = original_partitions(X, y)
    assert not set(val) & set(excluded)
    output = args.run / 'inference_verification'
    output.mkdir(exist_ok=True)
    input_path = output / 'validation_inputs.csv'
    X.loc[val].to_csv(input_path, index=False)  # Local ignored development records only.
    checks = {}
    with np.load(args.run / 'validation_predictions.npz') as saved:
        np.testing.assert_array_equal(saved['labels'], y.loc[val])
        for name in manifest['models']:
            scores = score_csv(args.run, input_path, output / f'{name}.csv', name)
            expected = saved[name]
            rtol, atol = (1e-6, 1e-7) if name == 'pytorch_mlp' else (1e-12, 1e-12)
            np.testing.assert_allclose(scores.default_score, expected, rtol=rtol, atol=atol)
            np.testing.assert_array_equal(scores.prediction, expected >= manifest['threshold'])
            checks[name] = {'passed': True, 'validation_rows': len(scores),
                            'max_abs_score_difference': float(np.max(np.abs(scores.default_score.to_numpy() - expected))),
                            'binary_predictions_identical': True, 'rtol': rtol, 'atol': atol}
    report = {'passed': True, 'device': 'cpu', 'test_evaluated': False,
              'validation_index_sha256': hashlib.sha256(np.asarray(val, dtype=np.int64).tobytes()).hexdigest(),
              'models': checks}
    (args.run / 'inference_verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
