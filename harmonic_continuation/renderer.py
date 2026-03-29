from __future__ import annotations

import numpy as np
import librosa
from scipy.ndimage import convolve1d
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mel_filter(
    sr: int,
    n_fft: int,
    *,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    if fmax is None:
        fmax = sr / 2.0
    return librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=False,
        norm="slaney",
    ).astype(np.float32)


def mel_forward(filter_bank: np.ndarray, linear_spec: np.ndarray) -> np.ndarray:
    return np.asarray(filter_bank, dtype=np.float32) @ np.asarray(linear_spec, dtype=np.float32)


def mel_inverse_pinv(filter_bank: np.ndarray, mel_spec: np.ndarray) -> np.ndarray:
    filter_pinv = np.linalg.pinv(np.asarray(filter_bank, dtype=np.float32))
    linear_hat = filter_pinv @ np.asarray(mel_spec, dtype=np.float32)
    return np.clip(linear_hat, 0.0, None).astype(np.float32)


def _gaussian_kernel_1d(sigma_bins: float, truncate: float = 3.0) -> np.ndarray | None:
    sigma_bins = float(sigma_bins)
    if sigma_bins <= 0.0:
        return None
    radius = max(1, int(np.ceil(truncate * sigma_bins)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma_bins) ** 2)
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def linear_frequency_blur(linear_spec: np.ndarray, sigma_bins: float) -> np.ndarray:
    kernel = _gaussian_kernel_1d(sigma_bins)
    if kernel is None:
        return np.asarray(linear_spec, dtype=np.float32)
    return convolve1d(np.asarray(linear_spec, dtype=np.float32), kernel, axis=0, mode="nearest")


def thicken_mel_in_linear_frequency(
    filter_bank: np.ndarray,
    mel_spec: np.ndarray,
    *,
    sigma_bins: float,
) -> np.ndarray:
    sigma_bins = float(sigma_bins)
    if sigma_bins <= 0.0:
        return np.clip(np.asarray(mel_spec, dtype=np.float32), 0.0, None)

    linear_seed = mel_inverse_pinv(filter_bank, mel_spec)
    linear_blur = linear_frequency_blur(linear_seed, sigma_bins)
    linear_thick = np.maximum(linear_seed, linear_blur)
    mel_thick = mel_forward(filter_bank, linear_thick)
    return np.clip(mel_thick, 0.0, None).astype(np.float32)


def build_thickened_mel_basis(
    filter_bank: np.ndarray,
    *,
    sigma_bins: float,
    normalize: str = "peak",
) -> np.ndarray:
    n_mels = int(filter_bank.shape[0])
    eye = np.eye(n_mels, dtype=np.float32)
    basis = thicken_mel_in_linear_frequency(filter_bank, eye, sigma_bins=sigma_bins)

    if normalize == "peak":
        scale = np.maximum(np.max(basis, axis=0, keepdims=True), 1e-8)
        basis = basis / scale
    elif normalize == "sum":
        scale = np.maximum(np.sum(basis, axis=0, keepdims=True), 1e-8)
        basis = basis / scale
    elif normalize not in (None, "none"):
        raise ValueError(f"Unsupported basis normalization: {normalize}")

    return np.clip(basis.astype(np.float32), 0.0, None)


def build_mel_center_freqs(
    *,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float,
) -> np.ndarray:
    return librosa.mel_frequencies(n_mels=n_mels + 2, fmin=fmin, fmax=fmax, htk=False)[1:-1].astype(
        np.float32
    )


def build_soft_harmonic_warp(
    mel_center_freqs: np.ndarray,
    *,
    num_harmonics: int,
    fmax: float,
) -> np.ndarray:
    mel_center_freqs = np.asarray(mel_center_freqs, dtype=np.float32)
    num_bins = int(mel_center_freqs.shape[0])
    mel_bin_index = np.arange(num_bins, dtype=np.float32)
    soft_warp = np.zeros((num_harmonics, num_bins, num_bins), dtype=np.float32)

    for harmonic_index in range(num_harmonics):
        harmonic = float(harmonic_index + 1)
        target_freqs = harmonic * mel_center_freqs
        valid = target_freqs <= float(fmax)
        if not np.any(valid):
            continue

        mapped = np.interp(
            target_freqs[valid],
            mel_center_freqs,
            mel_bin_index,
            left=0.0,
            right=float(num_bins - 1),
        )
        lower = np.floor(mapped).astype(np.int64)
        upper = np.ceil(mapped).astype(np.int64)
        frac = mapped - lower.astype(np.float32)
        valid_indices = np.flatnonzero(valid)

        same_bin = lower == upper
        if np.any(same_bin):
            soft_warp[harmonic_index, lower[same_bin], valid_indices[same_bin]] = 1.0

        split = ~same_bin
        if np.any(split):
            split_cols = valid_indices[split]
            lower_split = lower[split]
            upper_split = upper[split]
            frac_split = frac[split]
            soft_warp[harmonic_index, lower_split, split_cols] = 1.0 - frac_split
            soft_warp[harmonic_index, upper_split, split_cols] = frac_split

    return soft_warp


def build_hard_harmonic_lookup(
    mel_center_freqs: np.ndarray,
    *,
    num_harmonics: int,
    fmax: float,
) -> np.ndarray:
    mel_center_freqs = np.asarray(mel_center_freqs, dtype=np.float32)
    num_bins = int(mel_center_freqs.shape[0])
    mel_bin_index = np.arange(num_bins, dtype=np.float32)
    lookup = np.full((num_harmonics, num_bins), -1, dtype=np.int64)

    for harmonic_index in range(num_harmonics):
        harmonic = float(harmonic_index + 1)
        target_freqs = harmonic * mel_center_freqs
        valid = target_freqs <= float(fmax)
        if not np.any(valid):
            continue
        mapped = np.interp(
            target_freqs[valid],
            mel_center_freqs,
            mel_bin_index,
            left=0.0,
            right=float(num_bins - 1),
        )
        lookup[harmonic_index, valid] = np.rint(mapped).astype(np.int64)

    return lookup


class HarmonicRenderer(nn.Module):
    def __init__(
        self,
        *,
        sample_rate: int,
        n_fft: int,
        n_mels: int = 128,
        num_harmonics: int = 8,
        sigma_bins: float = 2.0,
        fmin: float = 0.0,
        fmax: float | None = None,
        basis_normalize: str = "peak",
    ) -> None:
        super().__init__()
        if fmax is None:
            fmax = sample_rate / 2.0

        filter_bank = build_mel_filter(
            sample_rate,
            n_fft,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
        )
        basis = build_thickened_mel_basis(
            filter_bank,
            sigma_bins=sigma_bins,
            normalize=basis_normalize,
        )
        mel_center_freqs = build_mel_center_freqs(
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
        )
        soft_warp = build_soft_harmonic_warp(
            mel_center_freqs,
            num_harmonics=num_harmonics,
            fmax=fmax,
        )
        hard_lookup = build_hard_harmonic_lookup(
            mel_center_freqs,
            num_harmonics=num_harmonics,
            fmax=fmax,
        )
        templates = np.einsum("fm,hmj->hfj", basis, soft_warp, optimize=True).astype(np.float32)

        self.n_mels = int(n_mels)
        self.num_harmonics = int(num_harmonics)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.sigma_bins = float(sigma_bins)
        self.register_buffer("basis", torch.from_numpy(basis), persistent=False)
        self.register_buffer("soft_warp", torch.from_numpy(soft_warp), persistent=False)
        self.register_buffer("hard_lookup", torch.from_numpy(hard_lookup), persistent=False)
        self.register_buffer("mel_center_freqs", torch.from_numpy(mel_center_freqs), persistent=False)
        self.register_buffer("templates", torch.from_numpy(templates), persistent=False)

    def forward_soft(
        self,
        pitch_logits: torch.Tensor,
        amp_logits: torch.Tensor,
        *,
        time_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pitch_prob = torch.softmax(pitch_logits, dim=-1)
        amp = F.softplus(amp_logits).transpose(1, 2)
        rendered_templates = torch.einsum("btj,hfj->bhtf", pitch_prob, self.templates)
        pred_mel = torch.einsum("bht,bhtf->btf", amp, rendered_templates).transpose(1, 2)

        if time_mask is not None:
            pred_mel = pred_mel * time_mask[:, None, :].to(pred_mel.dtype)

        return {
            "pred_mel": pred_mel,
            "pitch_prob": pitch_prob,
            "amp": amp,
        }

    def forward_hard(
        self,
        pitch_logits: torch.Tensor,
        *,
        time_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        c0_hard = pitch_logits.argmax(dim=-1)
        center_idx = self.hard_lookup[:, c0_hard].permute(1, 0, 2).contiguous()

        if time_mask is not None:
            valid = time_mask.bool()
            c0_hard = c0_hard.masked_fill(~valid, -1)
            center_idx = center_idx.masked_fill(~valid[:, None, :], -1)

        return {
            "c0_hard": c0_hard,
            "C_hard": center_idx,
        }
