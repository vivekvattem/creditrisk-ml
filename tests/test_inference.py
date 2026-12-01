"""Software-only inference checks using fictional rows and tiny fixture models."""
import contextlib
import importlib.metadata
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

from predict import load_bundle, main, read_inputs, score_csv
from train import FEATURE_COLUMNS, build_mlp, engineer, preprocessing, write_inference_manifest

EXAMPLE = Path(__file__).resolve().parents[1] / 'examples/synthetic_accounts.csv'


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.run_directory = Path(cls.directory.name)
        X, _ = read_inputs(EXAMPLE)
        X = pd.concat([X] * 10, ignore_index=True)
        cls.prep = preprocessing(engineer(X))
        values = cls.prep.fit_transform(engineer(X))
        cls.forest = RandomForestClassifier(n_estimators=3, random_state=42).fit(values, np.tile([0, 1, 0], 10))
        joblib.dump(cls.prep, cls.run_directory / 'preprocessor.joblib')
        joblib.dump(cls.forest, cls.run_directory / 'random_forest.joblib')
        torch.manual_seed(42)
        model = build_mlp(values.shape[1])
        torch.save({'state_dict': model.state_dict(), 'input_dim': values.shape[1]}, cls.run_directory / 'pytorch_model.pt')
        result = {'seed': 42, 'evaluation_status': 'Fictional software-test fixture; no performance claims.',
                  'run': {'transformed_features': values.shape[1], 'data_sha256': 'synthetic-fixture',
                          'packages': {'scikit-learn': importlib.metadata.version('scikit-learn')}}}
        (cls.run_directory / 'results.json').write_text(json.dumps(result))
        write_inference_manifest(cls.run_directory, include_torch=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_reordered_columns_and_text_ids_preserve_feature_order(self):
        original, identifiers = read_inputs(EXAMPLE)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reordered.csv'
            pd.read_csv(EXAMPLE).iloc[:, ::-1].to_csv(path, index=False)
            actual, ids = read_inputs(path)
        pd.testing.assert_frame_equal(original, actual)
        pd.testing.assert_series_equal(identifiers, ids)
        self.assertEqual(list(actual.columns), FEATURE_COLUMNS)
        self.assertEqual(ids.iloc[0], 'synthetic-001')

    def test_bad_headers_and_malformed_records_have_useful_errors(self):
        text = EXAMPLE.read_text()
        cases = [('', 'empty'), (text.splitlines()[0] + '\n', 'no data rows'),
                 (text.replace('ID,', 'LIMIT_BAL,', 1), 'duplicate'),
                 ('LIMIT_BAL\n1000\n', 'Missing fields'),
                 (text.splitlines()[0] + '\n1,2\n', 'expected')]
        for frame, message in [(pd.read_csv(EXAMPLE).assign(Y=0), 'Target columns'),
                               (pd.read_csv(EXAMPLE).assign(unexpected=0), 'Unexpected fields')]:
            cases.append((frame.to_csv(index=False), message))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.csv'
            for content, message in cases:
                with self.subTest(message=message):
                    path.write_text(content)
                    with self.assertRaisesRegex(ValueError, message):
                        read_inputs(path)

    def test_non_numeric_nan_strings_and_infinity_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.csv'
            for value in ['thirty', 'NaN', 'inf', '-inf']:
                with self.subTest(value=value):
                    frame = pd.read_csv(EXAMPLE).astype(object)
                    frame.loc[0, 'AGE'] = value
                    frame.to_csv(path, index=False)
                    with self.assertRaisesRegex(ValueError, 'AGE.*row'):
                        read_inputs(path)

    def test_category_and_integer_code_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.csv'
            for column, value in [('SEX', 3), ('EDUCATION', 9), ('MARRIAGE', 1.5),
                                  ('PAY_0', 1.5), ('PAY_2', 10), ('AGE', 0), ('LIMIT_BAL', 0)]:
                with self.subTest(column=column, value=value):
                    frame = pd.read_csv(EXAMPLE).astype(object)
                    frame.loc[0, column] = value
                    frame.to_csv(path, index=False)
                    with self.assertRaisesRegex(ValueError, column):
                        read_inputs(path)

    def test_blank_cells_use_saved_imputation_and_negative_bills_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path, output = Path(directory) / 'blank.csv', Path(directory) / 'out.csv'
            frame = pd.read_csv(EXAMPLE).astype(object)
            frame.loc[0, ['AGE', 'SEX', 'PAY_AMT1']] = ''
            frame.to_csv(path, index=False)
            result = score_csv(self.run_directory, path, output)
            self.assertTrue(np.isfinite(result.default_score).all())
            self.assertEqual(len(result), 3)
            X, _ = read_inputs(path)
            self.assertEqual(X.BILL_AMT1.iloc[2], -100)

    def test_forest_csv_predictions_match_direct_pipeline_without_refitting(self):
        X, identifiers = read_inputs(EXAMPLE)
        expected = self.forest.predict_proba(self.prep.transform(engineer(X)))[:, 1]
        with tempfile.TemporaryDirectory() as directory, patch(
                'sklearn.compose.ColumnTransformer.fit', side_effect=AssertionError('Inference must not fit')):
            output = Path(directory) / 'scores.csv'
            result = score_csv(self.run_directory, EXAMPLE, output, batch_size=2)
            np.testing.assert_allclose(result.default_score, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(result.prediction, expected >= .3)
            self.assertEqual(result.ID.tolist(), identifiers.tolist())
            self.assertEqual(result.row_number.tolist(), [1, 2, 3])
            self.assertEqual(pd.read_csv(output).shape, result.shape)

    def test_pytorch_paired_preprocessor_and_partial_batch_match_direct_loading(self):
        X, _ = read_inputs(EXAMPLE)
        prep, model, _ = load_bundle(self.run_directory, 'pytorch_mlp')
        self.assertFalse(model.training)
        with torch.no_grad():
            expected = torch.sigmoid(model(torch.as_tensor(prep.transform(engineer(X)), dtype=torch.float32)).squeeze(1)).numpy()
        with tempfile.TemporaryDirectory() as directory:
            result = score_csv(self.run_directory, EXAMPLE, Path(directory) / 'scores.csv', 'pytorch_mlp', batch_size=2)
        np.testing.assert_allclose(result.default_score, expected, rtol=1e-6, atol=1e-7)

    def test_changed_artifact_is_rejected_before_deserialization(self):
        for artifact in ['preprocessor.joblib', 'random_forest.joblib']:
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as directory:
                run = Path(directory) / 'copy'
                shutil.copytree(self.run_directory, run)
                with (run / artifact).open('ab') as handle:
                    handle.write(b'changed')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    load_bundle(run)

    def test_missing_manifest_and_unavailable_mlp_are_explained(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'Train into a new'):
                load_bundle(directory)
            run = Path(directory) / 'copy'
            shutil.copytree(self.run_directory, run)
            write_inference_manifest(run, include_torch=False)
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                load_bundle(run, 'pytorch_mlp')

    def test_threshold_boundary_is_inclusive_and_input_cannot_be_overwritten(self):
        model = Mock()
        model.predict_proba.return_value = np.array([[.7, .3], [.7001, .2999], [.69, .31]])
        with tempfile.TemporaryDirectory() as directory, patch('predict.load_bundle', return_value=(self.prep, model, {'threshold': .3, 'transformed_features': self.prep.transform(engineer(read_inputs(EXAMPLE)[0])).shape[1]})):
            result = score_csv(self.run_directory, EXAMPLE, Path(directory) / 'out.csv')
            self.assertEqual(result.prediction.tolist(), [1, 0, 1])
        with self.assertRaisesRegex(ValueError, 'Output must differ'):
            score_csv(self.run_directory, EXAMPLE, EXAMPLE)

    def test_cli_error_has_nonzero_exit_and_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            bad, output = Path(directory) / 'bad.csv', Path(directory) / 'output.csv'
            bad.write_text('LIMIT_BAL\n1000\n')
            stderr = io.StringIO()
            with patch('sys.argv', ['predict.py', '--run', str(self.run_directory), '--input', str(bad), '--output', str(output)]), contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as exc:
                    main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn('Missing fields', stderr.getvalue())
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
