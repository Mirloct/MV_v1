"""Independent training provenance regressions.

Data sources / inputs: seeded matrices, temporary SQLite studies, YAML/joblib
models and PyTorch latest/best checkpoint pairs; no real panel or OOT data.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog:
- 2026-11-29: Retained metric/seed collisions and foreign-best counterexamples.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import optuna
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sqlalchemy.pool import NullPool
import torch

from src.models.iforest import tune_iforest
from src.models.vae import VAEDetector


class StudyProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.X = np.random.default_rng(17).normal(size=(80, 4)).astype('float32')
        self.valid = np.arange(80) >= 60
        self.y = np.tile([0., 1.], 40)

    def tune(self, metric='pr_auc', seed=1, **kwargs):
        return tune_iforest(
            self.X, y=self.y, valid_mask=self.valid, n_trials=1,
            objective_metric=metric, random_state=seed, min_eval_positives=1,
            max_samples_range=(32, 32), max_features_range=(1., 1.),
            selection_top_k=0, early_stopping_patience=None,
            storage='sqlite:///' + (self.root/'study.db').as_posix(),
            best_params_path=str(self.root/'params.yaml'),
            model_out=str(self.root/'model.joblib'), **kwargs,
        )

    def oracle(self, seed, metric):
        forest = IsolationForest(n_estimators=300, max_samples=32,
                                 max_features=1., contamination=.005,
                                 random_state=seed, n_jobs=1)
        forest.fit(self.X[~self.valid])
        return metric(self.y[self.valid], -forest.score_samples(self.X[self.valid]))

    def test_metric_change_evaluates_the_requested_metric_and_replay_reuses(self):
        ap = self.tune()
        roc = self.tune('roc_auc')
        self.assertAlmostEqual(ap.best_value, self.oracle(1, average_precision_score))
        self.assertAlmostEqual(roc.best_value, self.oracle(1, roc_auc_score))
        self.assertNotEqual(ap.study_name, roc.study_name)
        replay = self.tune('roc_auc')
        self.assertEqual(len(replay.trials), 1)
        self.assertEqual(replay.trials[0].datetime_start, roc.trials[0].datetime_start)

    def test_seed_change_evaluates_new_forests_even_with_a_fixed_tag(self):
        first = self.tune(seed=1, study_tag='operator')
        changed = self.tune(seed=99, study_tag='operator')
        self.assertAlmostEqual(changed.best_value, self.oracle(99, average_precision_score))
        self.assertNotEqual(first.study_name, changed.study_name)

    def test_pre_guard_named_study_cannot_supply_a_stale_complete_trial(self):
        storage = 'sqlite:///' + (self.root/'study.db').as_posix()
        backend = optuna.storages.RDBStorage(storage, engine_kwargs={'poolclass': NullPool})
        old = optuna.create_study(storage=backend, study_name='iforest_operator',
                                  direction='maximize')
        old.add_trial(optuna.trial.create_trial(
            value=.999, params={'max_samples': 32, 'max_features': 1.},
            distributions={'max_samples': optuna.distributions.IntDistribution(32, 32, log=True),
                           'max_features': optuna.distributions.FloatDistribution(1., 1.)}))
        current = self.tune('roc_auc', study_tag='operator')
        self.assertAlmostEqual(current.best_value, self.oracle(1, roc_auc_score))
        self.assertEqual(len(old.trials), 1)


class BestCheckpointProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.X = np.random.default_rng(17).normal(size=(80, 4)).astype('float32')
        self.valid = np.arange(80) >= 60
        self.kw = dict(latent_dim=3, hidden_dim=8, n_layers=1, batch_size=64,
                       epochs=1, random_state=1, device='cpu')
        self.original = VAEDetector(**self.kw).fit(
            self.X, valid_mask=self.valid, checkpoint_dir=str(self.root))
        self.latest = self.root/'checkpoint.pth'
        self.best = self.root/'best_model.pth'
        self.expected = torch.load(self.latest, weights_only=False)

    def assert_weights(self, detector, expected):
        actual = detector.model_.state_dict()
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def assert_rejected(self):
        detector = VAEDetector(**self.kw)
        with self.assertRaisesRegex(RuntimeError, '(?s)VAE.*best checkpoint.*[Rr]etrain'):
            detector.fit(self.X, valid_mask=self.valid, checkpoint_dir=str(self.root))
        self.assert_weights(detector, self.expected['model_state_dict'])
        self.assertEqual(detector.data_fingerprint_, self.expected['config']['data_fingerprint'])

    def replace_best_and_rebind_digest(self, payload):
        torch.save(payload, self.best)
        latest = dict(self.expected)
        latest['best_checkpoint_sha256'] = hashlib.sha256(self.best.read_bytes()).hexdigest()
        torch.save(latest, self.latest)

    def test_exact_pair_replays_weights_and_persists_a_real_file_digest(self):
        self.assertEqual(self.expected['best_checkpoint_sha256'],
                         hashlib.sha256(self.best.read_bytes()).hexdigest())
        replay = VAEDetector(**self.kw).fit(
            self.X, valid_mask=self.valid, checkpoint_dir=str(self.root))
        self.assert_weights(replay, self.expected['model_state_dict'])
        np.testing.assert_array_equal(replay.score_samples(self.X),
                                      self.original.score_samples(self.X))
        self.assertEqual(replay.epochs_trained_, 1)

    def test_foreign_weights_with_unchanged_shapes_are_never_loaded(self):
        foreign = VAEDetector(**{**self.kw, 'random_state': 2}).fit(
            self.X+5, valid_mask=self.valid, checkpoint_dir=str(self.root/'foreign'))
        payload = torch.load(self.root/'foreign'/'best_model.pth', weights_only=False)
        self.assertFalse(np.allclose(foreign.score_samples(self.X),
                                     self.original.score_samples(self.X)))
        torch.save(payload, self.best)
        self.assert_rejected()

    def test_config_data_split_and_architecture_guard_is_independent_of_digest(self):
        original = self.best.read_bytes()
        for key, value in [('random_state', 99), ('data_fingerprint', 'other-split'),
                           ('architecture', 'mixed_v1'), ('architecture_version', 'other'),
                           ('architecture_fingerprint', 'other-layout')]:
            with self.subTest(key=key):
                self.best.write_bytes(original)
                payload = torch.load(self.best, weights_only=False)
                payload['config'][key] = value
                self.replace_best_and_rebind_digest(payload)
                self.assert_rejected()

    def test_actual_matrix_and_temporal_split_replacements_are_rejected(self):
        for name, matrix, valid in [('matrix', self.X+5, self.valid),
                                    ('split', self.X, np.arange(80) >= 70)]:
            with self.subTest(name=name):
                foreign = VAEDetector(**self.kw).fit(
                    matrix, valid_mask=valid, checkpoint_dir=str(self.root/name))
                payload = torch.load(self.root/name/'best_model.pth', weights_only=False)
                self.assertNotEqual(payload['config']['data_fingerprint'],
                                    self.expected['config']['data_fingerprint'])
                self.assertFalse(np.allclose(foreign.score_samples(self.X),
                                             self.original.score_samples(self.X)))
                self.replace_best_and_rebind_digest(payload)
                self.assert_rejected()

    def test_wrong_epoch_and_invalid_weights_cannot_partially_mutate_the_model(self):
        original = self.best.read_bytes()
        payload = torch.load(self.best, weights_only=False)
        payload['best_epoch'] += 1
        self.replace_best_and_rebind_digest(payload)
        self.assert_rejected()
        self.best.write_bytes(original)
        payload = torch.load(self.best, weights_only=False)
        key = next(iter(payload['model_state_dict']))
        payload['model_state_dict'][key] = torch.zeros(1)
        self.replace_best_and_rebind_digest(payload)
        self.assert_rejected()

    def test_missing_and_corrupt_best_do_not_silently_return_latest_weights(self):
        self.best.unlink()
        self.assert_rejected()
        self.best.write_bytes(b'not a torch checkpoint')
        self.assert_rejected()

    def test_legacy_pair_is_preserved_and_retrained_instead_of_unsafe_resume(self):
        latest = dict(self.expected)
        latest.pop('checkpoint_version', None)
        latest.pop('best_checkpoint_sha256', None)
        torch.save(latest, self.latest)
        legacy_bytes = self.latest.read_bytes()
        replay = VAEDetector(**self.kw).fit(
            self.X, valid_mask=self.valid, checkpoint_dir=str(self.root))
        quarantine = self.root/'checkpoint.pth.incompatible-onehot_v1'
        self.assertEqual(quarantine.read_bytes(), legacy_bytes)
        self.assert_weights(replay, self.expected['model_state_dict'])
        new = torch.load(self.latest, weights_only=False)
        self.assertEqual(new['best_checkpoint_sha256'], hashlib.sha256(self.best.read_bytes()).hexdigest())
