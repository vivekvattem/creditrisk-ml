"""Focused checks of grouping, excluded rows and probability diagnostics."""
import unittest

import numpy as np
import pandas as pd

from phase3 import (duplicate_audit, feature_groups, group_holdout, original_partitions,
                    reliability_bins, sigmoid_calibrate, threshold_row)
from train import FEATURE_COLUMNS


class Phase3Tests(unittest.TestCase):
    def frame(self, size=100):
        rng = np.random.default_rng(12)
        return pd.DataFrame(rng.integers(1, 5, size=(size, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)

    def test_exact_groups_ignore_target_id_and_row_index(self):
        X = self.frame(4)
        X.iloc[1] = X.iloc[0]
        X['Y'], X['ID'] = [0, 1, 0, 1], [100, 101, 102, 103]
        groups = feature_groups(X)
        self.assertEqual(groups.iloc[0], groups.iloc[1])
        self.assertNotEqual(groups.iloc[0], groups.iloc[2])
        changed = X.assign(Y=1 - X.Y, ID=999).set_axis([11, 21, 31, 41])
        np.testing.assert_array_equal(groups.to_numpy(), feature_groups(changed).to_numpy())

    def test_duplicate_counts_detect_conflicting_labels(self):
        X = pd.DataFrame([[value] * len(FEATURE_COLUMNS) for value in [1, 1, 1, 2, 2, 3]], columns=FEATURE_COLUMNS)
        y = pd.Series([0, 1, 0, 1, 1, 0])
        audit = duplicate_audit(X, y, [0, 3, 5], [1, 2, 4])
        self.assertEqual(audit['shared_patterns'], 2)
        self.assertEqual(audit['training_rows_in_shared_patterns'], 2)
        self.assertEqual(audit['validation_rows_in_shared_patterns'], 3)
        self.assertEqual(audit['shared_patterns_conflicting_labels'], 1)
        self.assertEqual(audit['shared_patterns_same_label'], 1)
        self.assertEqual(audit['duplicate_rows_beyond_first'], 3)

    def test_grouped_and_calibration_splits_keep_groups_and_exclude_test_rows(self):
        X = self.frame()
        X.iloc[1::10] = X.iloc[::10].to_numpy()
        y = pd.Series(np.tile([0, 0, 0, 1], 25))
        train, val, excluded = original_partitions(X, y)
        dev = np.sort(np.concatenate([train, val]))
        X = X.loc[dev]
        groups = feature_groups(X)
        outer_train, outer_val = group_holdout(X, groups, 3 / 17, 42)
        fit, cal = group_holdout(X.loc[outer_train], groups, .2, 43)
        self.assertEqual(set(fit) | set(cal) | set(outer_val), set(dev))
        self.assertFalse((set(fit) | set(cal) | set(outer_val)) & set(excluded))
        for a, b in [(fit, cal), (fit, outer_val), (cal, outer_val)]:
            self.assertFalse(set(groups.loc[a]) & set(groups.loc[b]))

    def test_reliability_bins_preserve_counts_and_include_probability_one(self):
        rows = reliability_bins([0, 1, 1, 1], [0., .1, .99, 1.])
        self.assertEqual(sum(r['count'] for r in rows), 4)
        self.assertEqual(rows[0]['count'], 1)
        self.assertEqual(rows[1]['count'], 1)
        self.assertEqual(rows[9]['count'], 2)
        self.assertEqual(rows[9]['observed_default_rate'], 1.)
        self.assertIsNone(rows[5]['mean_probability'])

    def test_threshold_counts_and_inclusive_boundary(self):
        y, scores = [0, 1, 1, 0], [.1, .3, .8, .5]
        result = threshold_row(y, scores, .3)
        self.assertEqual(result['flagged_accounts'], 3)
        self.assertEqual(result['true_positives'], 2)
        self.assertEqual(result['false_positives'], 1)
        self.assertEqual(result['false_negatives'], 0)
        self.assertEqual(result['precision'], 2 / 3)
        self.assertEqual(result['recall'], 1.)
        rows = [threshold_row(y, scores, t) for t in [.2, .3, .5]]
        self.assertEqual([r['flagged_accounts'] for r in rows], [3, 3, 2])

    def test_sigmoid_fits_only_calibration_observations(self):
        cal_scores = np.linspace(.05, .95, 40)
        labels = (cal_scores > .5).astype(int)
        a, first = sigmoid_calibrate(cal_scores, labels, [0., .25, 1.])
        _, second = sigmoid_calibrate(cal_scores, labels, [.9] * 200)
        np.testing.assert_array_equal(first.coef_, second.coef_)
        np.testing.assert_array_equal(first.intercept_, second.intercept_)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(((a >= 0) & (a <= 1)).all())


if __name__ == '__main__':
    unittest.main()
