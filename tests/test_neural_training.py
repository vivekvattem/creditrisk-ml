"""Small CPU checks of actual optimization, stopping and checkpoint restoration."""
import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from train import SEED, build_mlp, load_neural, train_neural


class NeuralTrainingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(64, 5)).astype(np.float32)
        self.y = (self.x[:, 0] > 0).astype(np.float32)
        self.val = rng.normal(size=(24, 5)).astype(np.float32)
        self.val_y = (self.val[:, 0] > 0).astype(np.float32)

    def test_optimization_history_and_checkpoint_round_trip(self):
        torch.manual_seed(SEED)
        initial = copy.deepcopy(build_mlp(5).state_dict())
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            scores, predict, device, info = train_neural(
                self.x, self.y, self.val, self.val_y, 3, Path(directory))
            model, checkpoint = load_neural(Path(directory) / 'pytorch_model.pt')
            with torch.no_grad():
                loaded_scores = torch.sigmoid(model(torch.from_numpy(self.val)).squeeze(1)).numpy()
            np.testing.assert_allclose(scores, loaded_scores, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(predict(self.val), predict(self.val))
            np.testing.assert_array_equal(np.load(Path(directory) / 'validation_scores.npy'), scores)
            self.assertTrue(any(not torch.equal(initial[k], checkpoint['state_dict'][k]) for k in initial))
            self.assertFalse(model.training)  # Dropout must be disabled for inference.
            self.assertEqual(device, 'cpu')
            self.assertEqual(info['completed_epochs'], 3)
            self.assertEqual(info['stop_reason'], 'max_epochs')
            history = pd.read_csv(Path(directory) / 'training_history.csv')
            self.assertEqual(history.epoch.tolist(), [1, 2, 3])
            self.assertTrue(np.isfinite(history[['train_loss', 'val_loss']]).all().all())
            self.assertEqual(checkpoint['best_epoch'], info['best_epoch'])

    def test_early_stopping_restores_best_weights_instead_of_final_weights(self):
        # Force validation degradation while retaining real train loss/gradients.
        validation_losses = iter([0.6, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5])
        models, snapshots = [], []
        real_loss = torch.nn.BCEWithLogitsLoss()

        def tracked_model(input_dim):
            model = build_mlp(input_dim)
            models.append(model)
            return model

        class ControlledLoss(torch.nn.Module):
            def forward(self, logits, labels):
                if torch.is_grad_enabled():
                    return real_loss(logits, labels)
                snapshots.append(copy.deepcopy(models[0].state_dict()))
                return logits.new_tensor(next(validation_losses))

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            with patch('train.build_mlp', side_effect=tracked_model), patch(
                    'torch.nn.BCEWithLogitsLoss', return_value=ControlledLoss()):
                _, _, _, info = train_neural(self.x, self.y, self.val, self.val_y, 20, directory)
            _, checkpoint = load_neural(Path(directory) / 'pytorch_model.pt')
            self.assertEqual(info['completed_epochs'], 7)
            self.assertEqual(info['best_epoch'], 2)
            self.assertEqual(info['stop_reason'], 'early_stopping')
            for name, tensor in checkpoint['state_dict'].items():
                self.assertTrue(torch.equal(tensor, snapshots[1][name]), name)
            self.assertTrue(any(not torch.equal(snapshots[1][k], snapshots[-1][k]) for k in snapshots[1]))

    def test_nonfinite_loss_fails_without_saving_a_checkpoint(self):
        for location in ('training', 'validation'):
            with self.subTest(location=location), tempfile.TemporaryDirectory() as directory:
                x, val = self.x.copy(), self.val.copy()
                (x if location == 'training' else val)[0, 0] = np.nan
                with self.assertRaisesRegex(RuntimeError, f'Non-finite {location} loss'):
                    train_neural(x, self.y, val, self.val_y, 1, directory)
                self.assertFalse((Path(directory) / 'pytorch_model.pt').exists())

    def test_zero_epochs_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'epochs must be at least 1'):
                train_neural(self.x, self.y, self.val, self.val_y, 0, directory)


if __name__ == '__main__':
    unittest.main()
