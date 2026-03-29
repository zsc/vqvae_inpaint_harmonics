from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    weight = mask.to(values.dtype)
    denom = weight.sum().clamp_min(eps)
    return (values * weight).sum() / denom


def compute_continuation_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    lambda_ent: float = 1e-4,
    lambda_tv: float = 1e-3,
    lambda_harm: float = 1e-4,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    pred_mel = outputs["pred_mel"]
    target_mel = batch["mel"]
    future_mask = batch["future_mask"]
    time_mask = batch["time_mask"]
    pitch_prob = outputs["pitch_prob"]
    amp = outputs["amp"]
    mel_center_freqs = outputs.get("mel_center_freqs")
    if mel_center_freqs is None:
        mel_center_freqs = batch["mel_center_freqs"]

    future_weight = future_mask[:, None, :].to(pred_mel.dtype).expand_as(pred_mel)
    mel_l1 = torch.abs(pred_mel - target_mel) * future_weight
    mel_loss = mel_l1.sum() / future_weight.sum().clamp_min(1.0)

    entropy = -(pitch_prob * torch.log(pitch_prob.clamp_min(eps))).sum(dim=-1)
    entropy_loss = _masked_mean(entropy, future_mask, eps=eps)

    log_freqs = torch.log(mel_center_freqs.to(pred_mel.device, pred_mel.dtype).clamp_min(eps))
    mean_log_freq = torch.einsum("btf,f->bt", pitch_prob, log_freqs)
    pair_mask = future_mask[:, 1:] * time_mask[:, :-1]
    tv_loss = _masked_mean(torch.abs(mean_log_freq[:, 1:] - mean_log_freq[:, :-1]), pair_mask, eps=eps)

    if amp.shape[1] > 1:
        monotone_violation = F.relu(amp[:, 1:, :] - amp[:, :-1, :])
        harm_weight = future_mask[:, None, :].to(monotone_violation.dtype).expand_as(monotone_violation)
        harm_loss = monotone_violation.mul(harm_weight).sum() / harm_weight.sum().clamp_min(1.0)
    else:
        harm_loss = pred_mel.new_zeros(())

    total_loss = mel_loss
    total_loss = total_loss + float(lambda_ent) * entropy_loss
    total_loss = total_loss + float(lambda_tv) * tv_loss
    total_loss = total_loss + float(lambda_harm) * harm_loss

    return {
        "loss": total_loss,
        "mel_loss": mel_loss,
        "entropy_loss": entropy_loss,
        "tv_loss": tv_loss,
        "harm_loss": harm_loss,
    }
