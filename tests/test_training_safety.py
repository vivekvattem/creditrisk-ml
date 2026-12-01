"""Focused checks for data validation, training-only fitting, and threshold choice."""
import tempfile
import unittest
import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from train import find_threshold, load_data, main, preprocessing


class TrainingSafetyTests(unittest.TestCase):
    def test_fractional_target_is_rejected_before_integer_conversion(self):
        # Casting first would silently change the invalid 0.5 label to 0.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.csv'
            pd.DataFrame({'Y': [0, 1, 0.5]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'binary target'):
                load_data(path)

    def test_heldout_values_do_not_change_fitted_preprocessing(self):
        training = pd.DataFrame({
            'LIMIT_BAL': [10., 20., np.nan], 'SEX': [1, 2, 1],
            'EDUCATION': [1, 2, 1], 'MARRIAGE': [1, 2, 1],
        })
        prep = preprocessing(training)
        prep.fit(training)
        num = prep.named_transformers_['num']
        self.assertEqual(num.named_steps['impute'].statistics_[0], 15.)
        self.assertEqual(num.named_steps['scale'].mean_[0], 15.)
        heldout = pd.DataFrame({
            'LIMIT_BAL': [1e9], 'SEX': [99], 'EDUCATION': [99], 'MARRIAGE': [99],
        })
        features = prep.transform(heldout)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(num.named_steps['impute'].statistics_[0], 15.)
        self.assertEqual(num.named_steps['scale'].mean_[0], 15.)
        self.assertEqual(prep.named_transformers_['cat'].named_steps['encode'].categories_[0].tolist(), [1, 2])

    def test_threshold_attains_best_observed_validation_f1(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        scores = np.array([0.1, 0.8, 0.2, 0.7, 0.4, 0.4])
        threshold = find_threshold(y, scores)
        actual = f1_score(y, scores >= threshold)
        expected = max(f1_score(y, scores >= t) for t in np.unique(scores))
        self.assertEqual(actual, expected)

    def test_test_evaluation_requires_explicit_opt_in(self):
        # Small synthetic input verifies CLI behavior, not real-data performance.
        columns = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0']
        columns += [f'PAY_{i}' for i in range(2, 7)]
        columns += [f'{prefix}_AMT{i}' for prefix in ('BILL', 'PAY') for i in range(1, 7)]
        rng = np.random.default_rng(9)
        frame = pd.DataFrame(rng.integers(1, 4, size=(100, len(columns))), columns=columns)
        frame['Y'] = np.tile([0, 0, 0, 1], 25)
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'synthetic.csv'
            frame.to_csv(data, index=False)
            for evaluate in (False, True):
                with self.subTest(evaluate_test=evaluate):
                    output = Path(directory) / str(evaluate)
                    argv = ['train.py', '--data', str(data), '--output', str(output), '--skip-torch']
                    if evaluate:
                        argv.append('--evaluate-test')
                    with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
                        main()
                    result = json.loads((output / 'results.json').read_text())
                    self.assertEqual(result['test_evaluated'], evaluate)
                    self.assertEqual('test' in result, evaluate)
                    self.assertIn('exploratory', result['evaluation_status'])
                    self.assertIsNone(result['run']['pytorch_device'])


if __name__ == '__main__':
    unittest.main()
