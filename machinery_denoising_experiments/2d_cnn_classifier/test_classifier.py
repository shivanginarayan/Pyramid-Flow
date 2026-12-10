"""Tests for pairing, metric semantics, and the connected PF inference path."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from data import (CLASSES, indexed, metrics, load_records, load_original_clean_records,
                  select_one_noisy_per_source, write_csv)


class ProtocolTests(unittest.TestCase):
    def test_metrics_with_imbalanced_predictions(self):
        score, cm = metrics(['good', 'good', 'broken', 'heavyload'], ['good'] * 4)
        self.assertEqual(cm, [[2, 0, 0], [1, 0, 0], [1, 0, 0]])
        self.assertAlmostEqual(score['accuracy'], .5)
        self.assertAlmostEqual(score['balanced_accuracy'], 1 / 3)
        self.assertAlmostEqual(score['macro_f1'], 2 / 9)

    def test_duplicate_pair_rejected(self):
        with self.assertRaises(ValueError):
            indexed([{'pair_id': '1'}, {'pair_id': '1'}], 'pair_id')

    def test_manifest_joins_by_identity_and_rejects_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pairs, mels = [], []
            for split in ('train', 'validation', 'test'):
                for state in CLASSES:
                    pid = len(pairs)
                    tensor = root / f'{pid}.pt'
                    tensor.touch()
                    pairs.append(dict(pair_id=pid, split=split, state=state, noise_class='drill',
                                      snr_db_requested=0, clean_source_path=f'clean{pid}.wav',
                                      noise_source_path=f'noise{pid}.wav', engine=state,
                                      clean_output_path=f'c{pid}.wav', noisy_output_path=f'n{pid}.wav'))
                    mels.append(dict(pair_id=pid, split=split, state=state, noise_class='drill',
                                     snr_db=0, tensor_path=str(tensor)))
            write_csv(root / 'pairs.csv', pairs)
            write_csv(root / 'mels.csv', list(reversed(mels)))
            self.assertEqual(len(load_records(root / 'pairs.csv', root / 'mels.csv')), 9)
            pairs[-1]['clean_source_path'] = pairs[0]['clean_source_path']
            write_csv(root / 'pairs.csv', pairs)
            with self.assertRaisesRegex(ValueError, 'shared across splits'):
                load_records(root / 'pairs.csv', root / 'mels.csv')

    def test_original_clean_loader_uses_one_row_per_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split in ('train', 'validation', 'test'):
                for state in CLASSES:
                    path = root / f'{split}_{state}.wav'
                    path.touch()
                    rows.append(dict(path=str(path), split=split, state=state,
                                     engine=state, clip_index=0))
            manifest = root / 'original.csv'
            write_csv(manifest, rows)
            records = load_original_clean_records(manifest)
            self.assertEqual(len(records), 9)
            self.assertEqual([sum(r['split'] == split for r in records)
                              for split in ('train', 'val', 'test')], [3, 3, 3])
            write_csv(manifest, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, 'Duplicate original clean'):
                load_original_clean_records(manifest)

    def test_one_noisy_variant_per_source_is_fixed_and_excludes_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            originals, pairs = [], []
            for split, state in [('train', 'good'), ('train', 'broken'),
                                 ('val', 'heavyload'), ('test', 'good')]:
                source = root / f'{split}_{state}.wav'
                originals.append(dict(path=str(source), split=split, state=state, engine=state))
                for snr in (-6, 0, 6):
                    noisy = root / f'{len(pairs)}.wav'
                    noisy.touch()
                    pairs.append(dict(pair_id=len(pairs), split=split, state=state,
                                      clean_source_path=str(source), snr_db_requested=snr,
                                      noisy_output_path=str(noisy), noise_class='workshop'))
            manifest = root / 'all_pairs.csv'
            write_csv(manifest, pairs)
            selected = select_one_noisy_per_source(manifest, originals, seed=42)
            self.assertEqual(selected, select_one_noisy_per_source(manifest, originals, seed=42))
            self.assertEqual(len(selected), 3)
            self.assertEqual({r['split'] for r in selected}, {'train', 'val'})
            self.assertEqual(len({r['clean_source_path'] for r in selected}), 3)
            pairs.pop()
            write_csv(manifest, pairs)
            with self.assertRaisesRegex(ValueError, 'exactly three SNR variants'):
                select_one_noisy_per_source(manifest, originals, seed=42)

    def test_packing_and_connected_inference(self):
        import torch
        import torch.nn.functional as F
        from export_pf import pack_mel, unpack_pf, denoise
        mel = torch.arange(128 * 259, dtype=torch.float32).reshape(128, 259) / 1000
        packed = pack_mel(mel)
        self.assertTrue(torch.equal(unpack_pf(packed)[0], mel))
        calls = []

        class Scheduler:
            timesteps = torch.tensor([1.0, 0.5])

            def step(self, model_output, timestep, sample):
                # Constant zero velocity -> identity within each stage.
                return SimpleNamespace(prev_sample=sample - .5 * model_output)

        class FakeModel:
            dtype = torch.float32
            scheduler = SimpleNamespace(start_sigmas={0: 1., 1: .8, 2: .5}, end_sigmas={0: 2/3, 1: 1/3, 2: 0.})

            def get_pyramid_latent(self, x, depth):
                mid = F.interpolate(x.squeeze(2), size=(16, 36), mode='bilinear').unsqueeze(2)
                low = F.interpolate(mid.squeeze(2), size=(8, 18), mode='bilinear').unsqueeze(2)
                return [low, mid, x]

            def dit(self, sample, **kwargs):
                calls.append(sample[0][0].clone())
                return [torch.zeros_like(sample[0][0])]

        model = FakeModel()
        output = denoise(model, [Scheduler() for _ in range(3)], packed, (None, None, None), 2)
        self.assertEqual([tuple(t.shape[-2:]) for t in calls], [(8,18)]*2 + [(16,36)]*2 + [(32,72)]*2)
        low, mid, full = model.get_pyramid_latent(packed, 2)
        up = lambda x, size: F.interpolate(x.squeeze(2), size=size, mode='nearest').unsqueeze(2)
        start1 = .8 * mid + .2 * up(low, (16, 36))
        clean1 = (start1 - mid / 3) / (2 / 3)
        start2 = .5 * full + .5 * up(clean1, (32, 72))
        self.assertTrue(torch.allclose(calls[2], start1, atol=1e-5))
        self.assertTrue(torch.allclose(output, unpack_pf(start2)[0], atol=1e-5))

    def test_baseline_identity_coverage_and_reference_checks(self):
        import numpy as np
        import torch
        from classifier import baseline_features
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records, rows = [], []
            for index, label in enumerate(CLASSES):
                pid = 100 + index
                clean = torch.zeros(128, 259)
                noisy = torch.full((128, 259), float(index + 1))
                tensor = root / f'{pid}.pt'
                output = root / f'{pid}.npy'
                torch.save(dict(pair_id=pid, state=label, clean=clean, noisy=noisy), tensor)
                np.save(output, clean.numpy())
                records.append(dict(pair_id=pid, state=label, noise_class='drill', snr_db=0,
                                    tensor_path=str(tensor), noisy_path=str(root / f'{pid}.wav')))
                rows.append(dict(pair_id=pid, motor_state=label, noise_class='drill', snr_db=0,
                                 noisy_mel_mse=float((index + 1)**2), output_norm_mel=str(output)))
            csv_path = root / 'baseline.csv'
            write_csv(csv_path, list(reversed(rows)))
            self.assertEqual(len(baseline_features(csv_path, records)), 3)
            write_csv(csv_path, rows[:2])
            with self.assertRaisesRegex(ValueError, 'Incomplete baseline'):
                baseline_features(csv_path, records)
            rows[0]['noisy_mel_mse'] = 99
            write_csv(csv_path, rows)
            with self.assertRaisesRegex(ValueError, 'MSE mismatch'):
                baseline_features(csv_path, records)


if __name__ == '__main__':
    unittest.main()
