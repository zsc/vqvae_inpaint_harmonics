from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .renderer import HarmonicRenderer


class TokenEncoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        pad_id: int,
        num_layers: int = 2,
        nhead: int = 6,
        dropout: float = 0.1,
        max_tokens: int = 2048,
        ff_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.pad_id = int(pad_id)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_tokens, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * ff_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.max_tokens = int(max_tokens)

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        batch_size, token_count = tokens.shape
        if token_count > self.max_tokens:
            raise ValueError(f"Token count {token_count} exceeds max_tokens={self.max_tokens}.")
        positions = torch.arange(token_count, device=tokens.device).unsqueeze(0).expand(batch_size, -1)
        x = self.embedding(tokens) + self.position_embedding(positions)
        x = self.norm(self.dropout(x))
        x = self.encoder(x, src_key_padding_mask=~token_mask.bool())
        return x * token_mask.unsqueeze(-1).to(x.dtype)


class PromptEncoder(nn.Module):
    def __init__(
        self,
        *,
        n_mels: int,
        d_model: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_mels + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, prompt_mel: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
        x = prompt_mel.transpose(1, 2)
        x = torch.cat([x, known_mask.unsqueeze(-1).to(x.dtype)], dim=-1)
        return self.norm(self.net(x))


class ContinuationModel(nn.Module):
    def __init__(
        self,
        *,
        renderer: HarmonicRenderer,
        vocab_size: int,
        pad_id: int = 0,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 6,
        dropout: float = 0.1,
        token_layers: int = 2,
        max_frames: int = 1024,
        max_tokens: int = 2048,
        ff_multiplier: int = 4,
    ) -> None:
        super().__init__()
        self.renderer = renderer
        self.token_encoder = TokenEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            pad_id=pad_id,
            num_layers=token_layers,
            nhead=nhead,
            dropout=dropout,
            max_tokens=max_tokens,
            ff_multiplier=ff_multiplier,
        )
        self.prompt_encoder = PromptEncoder(
            n_mels=renderer.n_mels,
            d_model=d_model,
            dropout=dropout,
        )
        self.frame_position_embedding = nn.Embedding(max_frames, d_model)
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * ff_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_backbone = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.pitch_head = nn.Linear(d_model, renderer.n_mels)
        self.amp_head = nn.Linear(d_model, renderer.num_harmonics)
        self.output_norm = nn.LayerNorm(d_model)
        self.max_frames = int(max_frames)

    @staticmethod
    def upsample_token_features(
        token_features: torch.Tensor,
        token_mask: torch.Tensor,
        time_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, hidden_dim = token_features.shape
        target_frames = time_mask.shape[1]
        device = token_features.device
        dtype = token_features.dtype

        token_lengths = token_mask.sum(dim=1).long()
        time_lengths = time_mask.sum(dim=1).long()
        if torch.any(token_lengths <= 0):
            raise ValueError("All samples must contain at least one token.")

        frame_positions = torch.arange(target_frames, device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1)
        token_span = (token_lengths - 1).clamp_min(1).to(dtype).unsqueeze(1)
        frame_span = (time_lengths - 1).clamp_min(1).to(dtype).unsqueeze(1)
        scaled_positions = frame_positions * token_span / frame_span

        left = torch.floor(scaled_positions).long()
        right = torch.ceil(scaled_positions).long()
        max_token_index = (token_lengths - 1).clamp_min(0).unsqueeze(1)
        left = torch.minimum(left, max_token_index)
        right = torch.minimum(right, max_token_index)
        frac = (scaled_positions - left.to(dtype)).unsqueeze(-1)

        gather_left = left.unsqueeze(-1).expand(-1, -1, hidden_dim)
        gather_right = right.unsqueeze(-1).expand(-1, -1, hidden_dim)
        left_values = torch.gather(token_features, 1, gather_left)
        right_values = torch.gather(token_features, 1, gather_right)
        upsampled = left_values * (1.0 - frac) + right_values * frac
        return upsampled * time_mask.unsqueeze(-1).to(dtype)

    def forward(
        self,
        *,
        mel: torch.Tensor,
        tokens: torch.Tensor,
        time_mask: torch.Tensor,
        token_mask: torch.Tensor,
        known_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size, _, num_frames = mel.shape
        if num_frames > self.max_frames:
            raise ValueError(f"Frame count {num_frames} exceeds max_frames={self.max_frames}.")

        prompt_mel = mel * known_mask[:, None, :].to(mel.dtype)
        token_features = self.token_encoder(tokens, token_mask)
        token_frame_features = self.upsample_token_features(token_features, token_mask, time_mask)
        prompt_features = self.prompt_encoder(prompt_mel, known_mask)

        positions = torch.arange(num_frames, device=mel.device).unsqueeze(0).expand(batch_size, -1)
        frame_pos = self.frame_position_embedding(positions)
        x = self.fusion(torch.cat([token_frame_features, prompt_features], dim=-1))
        x = x + frame_pos
        x = self.temporal_backbone(x, src_key_padding_mask=~time_mask.bool())
        x = self.output_norm(x) * time_mask.unsqueeze(-1).to(x.dtype)

        pitch_logits = self.pitch_head(x)
        amp_logits = self.amp_head(x)
        render_out = self.renderer.forward_soft(
            pitch_logits,
            amp_logits,
            time_mask=time_mask,
        )
        hard_out = self.renderer.forward_hard(
            pitch_logits,
            time_mask=time_mask,
        )
        full_out = mel * known_mask[:, None, :].to(mel.dtype) + render_out["pred_mel"] * (
            1.0 - known_mask[:, None, :].to(mel.dtype)
        )

        return {
            "pred_mel": render_out["pred_mel"],
            "full_out": full_out,
            "pitch_logits": pitch_logits,
            "pitch_prob": render_out["pitch_prob"],
            "amp_logits": amp_logits,
            "amp": render_out["amp"],
            "c0_hard": hard_out["c0_hard"],
            "C_hard": hard_out["C_hard"],
        }
