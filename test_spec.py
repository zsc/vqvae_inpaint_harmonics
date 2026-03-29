from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from harmonic_continuation import (
    ContinuationModel,
    HarmonicRenderer,
    PairedMelTokenDataset,
    collate_paired_batch,
    compute_continuation_losses,
)


class HarmonicSpecTest(unittest.TestCase):
    def test_table_construction(self) -> None:
        renderer = HarmonicRenderer(
            sample_rate=24000,
            n_fft=512,
            n_mels=16,
            num_harmonics=5,
            sigma_bins=1.0,
            fmin=0.0,
            fmax=12000.0,
        )
        soft_warp = renderer.soft_warp.cpu()
        hard_lookup = renderer.hard_lookup.cpu()
        mel_center_freqs = renderer.mel_center_freqs.cpu().numpy()

        self.assertEqual(tuple(soft_warp.shape), (5, 16, 16))
        non_zero_per_column = (soft_warp > 0).sum(dim=1)
        self.assertTrue(torch.all(non_zero_per_column <= 2).item())

        for harmonic_index in range(5):
            harmonic = harmonic_index + 1
            target_freqs = harmonic * mel_center_freqs
            valid = target_freqs <= renderer.fmax
            column_sums = soft_warp[harmonic_index].sum(dim=0)
            self.assertTrue(torch.allclose(column_sums[torch.from_numpy(valid)], torch.ones_like(column_sums[torch.from_numpy(valid)])))
            self.assertTrue(torch.all(column_sums[~torch.from_numpy(valid)] == 0).item())

        valid_lookup = (hard_lookup == -1) | ((hard_lookup >= 0) & (hard_lookup < 16))
        self.assertTrue(torch.all(valid_lookup).item())

    def test_gradient_flow(self) -> None:
        renderer = HarmonicRenderer(
            sample_rate=24000,
            n_fft=512,
            n_mels=16,
            num_harmonics=4,
            sigma_bins=1.0,
        )
        pitch_logits = torch.randn(2, 9, 16, requires_grad=True)
        amp_logits = torch.randn(2, 9, 4, requires_grad=True)
        time_mask = torch.ones(2, 9)
        outputs = renderer.forward_soft(pitch_logits, amp_logits, time_mask=time_mask)
        loss = outputs["pred_mel"].mean()
        loss.backward()

        self.assertIsNotNone(pitch_logits.grad)
        self.assertIsNotNone(amp_logits.grad)
        self.assertTrue(torch.isfinite(pitch_logits.grad).all().item())
        self.assertTrue(torch.isfinite(amp_logits.grad).all().item())

    def test_variable_length_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sample_specs = []
            mel_lengths = [12, 7]
            token_lengths = [5, 3]

            for index, (time_steps, token_count) in enumerate(zip(mel_lengths, token_lengths)):
                mel = np.random.rand(128, time_steps).astype(np.float32)
                tokens = np.arange(token_count, dtype=np.int64) + 1
                mel_path = root / f"mel_{index}.npy"
                token_path = root / f"tokens_{index}.npy"
                np.save(mel_path, mel)
                np.save(token_path, tokens)
                sample_specs.append(
                    {
                        "id": f"sample-{index}",
                        "mel": mel_path.name,
                        "tokens": token_path.name,
                    }
                )

            manifest_path = root / "train.jsonl"
            with manifest_path.open("w", encoding="utf-8") as handle:
                for spec in sample_specs:
                    handle.write(json.dumps(spec) + "\n")

            dataset = PairedMelTokenDataset(manifest_path, n_mels=128, pad_id=0, default_prefix_ratio=0.5)
            batch = collate_paired_batch([dataset[0], dataset[1]], pad_id=0, n_mels=128)

            self.assertEqual(tuple(batch["mel"].shape), (2, 128, 12))
            self.assertEqual(tuple(batch["tokens"].shape), (2, 5))
            self.assertTrue(torch.equal(batch["time_mask"][0], torch.tensor([1.0] * 12)))
            self.assertTrue(torch.equal(batch["time_mask"][1], torch.tensor([1.0] * 7 + [0.0] * 5)))

            renderer = HarmonicRenderer(
                sample_rate=24000,
                n_fft=512,
                n_mels=128,
                num_harmonics=4,
                sigma_bins=1.0,
            )
            model = ContinuationModel(
                renderer=renderer,
                vocab_size=64,
                pad_id=0,
                d_model=96,
                nhead=6,
                num_layers=2,
                token_layers=1,
                dropout=0.0,
                max_frames=16,
                max_tokens=8,
            )
            outputs = model(
                mel=batch["mel"],
                tokens=batch["tokens"],
                time_mask=batch["time_mask"],
                token_mask=batch["token_mask"],
                known_mask=batch["known_mask"],
            )

            self.assertEqual(tuple(outputs["C_hard"].shape), (2, 4, 12))
            self.assertTrue(torch.all(outputs["C_hard"][1, :, 7:] == -1).item())

            batch["mel_center_freqs"] = model.renderer.mel_center_freqs
            losses = compute_continuation_losses(outputs, batch)
            self.assertTrue(torch.isfinite(losses["loss"]).item())


if __name__ == "__main__":
    unittest.main()
