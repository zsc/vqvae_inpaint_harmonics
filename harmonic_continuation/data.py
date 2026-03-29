from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    mel_path: Path
    token_path: Path
    mel_key: str | None = None
    token_key: str | None = None
    num_frames: int | None = None
    num_tokens: int | None = None
    prefix_frames: int | None = None
    prefix_ratio: float | None = None


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _load_json_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".jsonl":
        with manifest_path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if suffix == ".json":
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
            return payload["samples"]
    raise ValueError(
        f"Unsupported manifest format for {manifest_path}. Use .jsonl or .json."
    )


def _select_payload_array(payload: Any, key: str | None, *, fallback_keys: tuple[str, ...]) -> Any:
    if isinstance(payload, torch.Tensor):
        return payload
    if isinstance(payload, np.ndarray):
        return payload
    if isinstance(payload, dict):
        if key is not None:
            if key not in payload:
                raise KeyError(f"Key '{key}' not found in payload.")
            return payload[key]
        for candidate in fallback_keys:
            if candidate in payload:
                return payload[candidate]
        if len(payload) == 1:
            return next(iter(payload.values()))
    raise ValueError("Could not select an array from payload. Provide an explicit key.")


def _load_array(path: Path, key: str | None, *, fallback_keys: tuple[str, ...]) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    if suffix == ".npz":
        with np.load(path) as payload:
            if key is not None:
                if key not in payload.files:
                    raise KeyError(f"Key '{key}' not found in {path}.")
                return payload[key]
            for candidate in fallback_keys:
                if candidate in payload.files:
                    return payload[candidate]
            if len(payload.files) == 1:
                return payload[payload.files[0]]
        raise ValueError(f"Could not infer key for {path}.")
    if suffix in {".pt", ".pth"}:
        payload = torch.load(path, map_location="cpu")
        value = _select_payload_array(payload, key, fallback_keys=fallback_keys)
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)
    raise ValueError(f"Unsupported array file: {path}")


def _inspect_array_shape(path: Path, key: str | None, *, fallback_keys: tuple[str, ...]) -> tuple[int, ...]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return tuple(np.load(path, mmap_mode="r").shape)
    if suffix == ".npz":
        with np.load(path) as payload:
            if key is not None:
                return tuple(payload[key].shape)
            for candidate in fallback_keys:
                if candidate in payload.files:
                    return tuple(payload[candidate].shape)
            if len(payload.files) == 1:
                return tuple(payload[payload.files[0]].shape)
        raise ValueError(f"Could not infer key for {path}.")
    if suffix in {".pt", ".pth"}:
        payload = torch.load(path, map_location="cpu")
        value = _select_payload_array(payload, key, fallback_keys=fallback_keys)
        return tuple(np.asarray(value).shape)
    raise ValueError(f"Unsupported array file: {path}")


def _normalize_mel(mel: np.ndarray, n_mels: int) -> np.ndarray:
    mel = np.asarray(mel)
    if mel.ndim == 3 and 1 in mel.shape:
        mel = np.squeeze(mel)
    if mel.ndim != 2:
        raise ValueError(f"Mel must be 2D after squeeze, got shape {mel.shape}.")
    if mel.shape[0] == n_mels:
        mel_2d = mel
    elif mel.shape[1] == n_mels:
        mel_2d = mel.T
    else:
        raise ValueError(f"Mel shape {mel.shape} does not contain n_mels={n_mels}.")
    return mel_2d.astype(np.float32, copy=False)


def _normalize_tokens(tokens: np.ndarray) -> np.ndarray:
    tokens = np.asarray(tokens)
    tokens = np.squeeze(tokens)
    if tokens.ndim != 1:
        raise ValueError(f"Tokens must be 1D after squeeze, got shape {tokens.shape}.")
    return tokens.astype(np.int64, copy=False)


def _coerce_prefix_frames(total_frames: int, prefix_frames: int | None, prefix_ratio: float) -> int:
    if prefix_frames is not None:
        prefix = int(prefix_frames)
    else:
        prefix = int(math.floor(float(prefix_ratio) * total_frames))
    return max(0, min(prefix, total_frames))


def load_manifest(
    manifest_path: str | Path,
    *,
    default_prefix_ratio: float = 0.5,
) -> list[SampleSpec]:
    manifest = Path(manifest_path).resolve()
    raw_entries = _load_json_manifest(manifest)
    base_dir = manifest.parent
    specs: list[SampleSpec] = []

    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry at index {index} must be a dict.")
        mel_path = entry.get("mel")
        token_path = entry.get("tokens", entry.get("token"))
        if mel_path is None or token_path is None:
            raise ValueError("Each manifest entry must include 'mel' and 'tokens'/'token'.")
        sample_id = str(entry.get("id", index))
        specs.append(
            SampleSpec(
                sample_id=sample_id,
                mel_path=_resolve_path(base_dir, str(mel_path)),
                token_path=_resolve_path(base_dir, str(token_path)),
                mel_key=entry.get("mel_key"),
                token_key=entry.get("token_key", entry.get("tokens_key")),
                num_frames=entry.get("num_frames"),
                num_tokens=entry.get("num_tokens"),
                prefix_frames=entry.get("prefix_frames", entry.get("known_frames")),
                prefix_ratio=entry.get("prefix_ratio", default_prefix_ratio),
            )
        )
    return specs


class PairedMelTokenDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest_path: str | Path,
        *,
        n_mels: int = 128,
        pad_id: int = 0,
        default_prefix_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path).resolve()
        self.n_mels = int(n_mels)
        self.pad_id = int(pad_id)
        self.default_prefix_ratio = float(default_prefix_ratio)
        self.samples = load_manifest(
            self.manifest_path,
            default_prefix_ratio=self.default_prefix_ratio,
        )
        self.frame_lengths: list[int] = []
        self.token_lengths: list[int] = []
        self._populate_lengths()

    def _populate_lengths(self) -> None:
        for sample in self.samples:
            frame_count = sample.num_frames
            token_count = sample.num_tokens

            if frame_count is None:
                mel_shape = _inspect_array_shape(
                    sample.mel_path,
                    sample.mel_key,
                    fallback_keys=("mel", "arr_0"),
                )
                if len(mel_shape) == 3 and 1 in mel_shape:
                    mel_shape = tuple(dim for dim in mel_shape if dim != 1)
                if len(mel_shape) != 2:
                    raise ValueError(f"Mel at {sample.mel_path} has invalid shape {mel_shape}.")
                if mel_shape[0] == self.n_mels:
                    frame_count = int(mel_shape[1])
                elif mel_shape[1] == self.n_mels:
                    frame_count = int(mel_shape[0])
                else:
                    raise ValueError(
                        f"Mel at {sample.mel_path} does not match n_mels={self.n_mels}: {mel_shape}"
                    )

            if token_count is None:
                token_shape = _inspect_array_shape(
                    sample.token_path,
                    sample.token_key,
                    fallback_keys=("tokens", "token", "arr_0"),
                )
                token_count = int(np.prod(token_shape))

            if frame_count <= 0 or token_count <= 0:
                raise ValueError(
                    f"Sample {sample.sample_id} has non-positive lengths: T={frame_count}, N={token_count}."
                )

            self.frame_lengths.append(int(frame_count))
            self.token_lengths.append(int(token_count))

    @property
    def max_frames(self) -> int:
        return max(self.frame_lengths)

    @property
    def max_tokens(self) -> int:
        return max(self.token_lengths)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        mel = _normalize_mel(
            _load_array(sample.mel_path, sample.mel_key, fallback_keys=("mel", "arr_0")),
            self.n_mels,
        )
        tokens = _normalize_tokens(
            _load_array(sample.token_path, sample.token_key, fallback_keys=("tokens", "token", "arr_0"))
        )
        prefix_frames = _coerce_prefix_frames(
            mel.shape[1],
            sample.prefix_frames,
            float(sample.prefix_ratio if sample.prefix_ratio is not None else self.default_prefix_ratio),
        )

        return {
            "sample_id": sample.sample_id,
            "mel": torch.from_numpy(mel),
            "tokens": torch.from_numpy(tokens),
            "num_frames": mel.shape[1],
            "num_tokens": tokens.shape[0],
            "prefix_frames": prefix_frames,
        }


def collate_paired_batch(
    samples: list[dict[str, Any]],
    *,
    pad_id: int,
    n_mels: int,
) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    batch_size = len(samples)
    max_frames = max(int(sample["num_frames"]) for sample in samples)
    max_tokens = max(int(sample["num_tokens"]) for sample in samples)

    mel = torch.zeros(batch_size, n_mels, max_frames, dtype=torch.float32)
    tokens = torch.full((batch_size, max_tokens), int(pad_id), dtype=torch.long)
    time_mask = torch.zeros(batch_size, max_frames, dtype=torch.float32)
    token_mask = torch.zeros(batch_size, max_tokens, dtype=torch.float32)
    known_mask = torch.zeros(batch_size, max_frames, dtype=torch.float32)
    future_mask = torch.zeros(batch_size, max_frames, dtype=torch.float32)
    prefix_frames = torch.zeros(batch_size, dtype=torch.long)
    num_frames = torch.zeros(batch_size, dtype=torch.long)
    num_tokens = torch.zeros(batch_size, dtype=torch.long)
    sample_ids: list[str] = []

    for batch_index, sample in enumerate(samples):
        sample_mel = sample["mel"]
        sample_tokens = sample["tokens"]
        frames = int(sample["num_frames"])
        token_count = int(sample["num_tokens"])
        prefix = int(sample["prefix_frames"])

        mel[batch_index, :, :frames] = sample_mel[:, :frames]
        tokens[batch_index, :token_count] = sample_tokens[:token_count]
        time_mask[batch_index, :frames] = 1.0
        token_mask[batch_index, :token_count] = 1.0
        known_mask[batch_index, :prefix] = 1.0
        future_mask[batch_index, prefix:frames] = 1.0
        prefix_frames[batch_index] = prefix
        num_frames[batch_index] = frames
        num_tokens[batch_index] = token_count
        sample_ids.append(str(sample["sample_id"]))

    return {
        "sample_ids": sample_ids,
        "mel": mel,
        "tokens": tokens,
        "time_mask": time_mask,
        "token_mask": token_mask,
        "known_mask": known_mask,
        "future_mask": future_mask,
        "prefix_frames": prefix_frames,
        "num_frames": num_frames,
        "num_tokens": num_tokens,
    }


class LengthBucketBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset: PairedMelTokenDataset,
        *,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        bucket_size_multiplier: int = 50,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.bucket_size_multiplier = max(1, int(bucket_size_multiplier))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            rng.shuffle(indices)

        bucket_size = self.batch_size * self.bucket_size_multiplier
        batches: list[list[int]] = []
        for start in range(0, len(indices), bucket_size):
            bucket = indices[start : start + bucket_size]
            bucket.sort(key=lambda idx: self.dataset.frame_lengths[idx], reverse=True)
            for batch_start in range(0, len(bucket), self.batch_size):
                batch = bucket[batch_start : batch_start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)

        yield from batches
