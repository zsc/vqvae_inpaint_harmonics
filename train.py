from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from harmonic_continuation import (
    ContinuationModel,
    HarmonicRenderer,
    LengthBucketBatchSampler,
    PairedMelTokenDataset,
    collate_paired_batch,
    compute_continuation_losses,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the vq06 harmonic continuation model.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--infer-vocab-size", action="store_true")
    parser.add_argument("--pad-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bucket-size-multiplier", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--num-harmonics", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--n-fft", type=int, default=1024)
    parser.add_argument("--fmin", type=float, default=0.0)
    parser.add_argument("--fmax", type=float)
    parser.add_argument("--sigma-bins", type=float, default=2.0)
    parser.add_argument("--basis-normalize", type=str, default="peak")
    parser.add_argument("--default-prefix-ratio", type=float, default=0.5)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--token-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-multiplier", type=int, default=4)
    parser.add_argument("--lambda-ent", type=float, default=1e-4)
    parser.add_argument("--lambda-tv", type=float, default=1e-3)
    parser.add_argument("--lambda-harm", type=float, default=1e-4)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def maybe_infer_vocab_size(
    args: argparse.Namespace,
    train_dataset: PairedMelTokenDataset,
    val_dataset: PairedMelTokenDataset | None,
) -> int:
    if args.vocab_size is not None:
        return int(args.vocab_size)
    if not args.infer_vocab_size:
        raise ValueError("Provide --vocab-size or enable --infer-vocab-size.")

    max_token = args.pad_id
    for dataset in [train_dataset, val_dataset]:
        if dataset is None:
            continue
        for index in range(len(dataset)):
            sample = dataset[index]
            max_token = max(max_token, int(sample["tokens"].max().item()))
    return max_token + 1


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def make_loader(
    dataset: PairedMelTokenDataset,
    *,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    num_workers: int,
    bucket_size_multiplier: int,
    seed: int,
    pin_memory: bool,
) -> tuple[DataLoader, LengthBucketBatchSampler]:
    sampler = LengthBucketBatchSampler(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        bucket_size_multiplier=bucket_size_multiplier,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=lambda samples: collate_paired_batch(
            samples,
            pad_id=dataset.pad_id,
            n_mels=dataset.n_mels,
        ),
    )
    return loader, sampler


def build_model(
    args: argparse.Namespace,
    *,
    vocab_size: int,
    max_frames: int,
    max_tokens: int,
    device: torch.device,
) -> ContinuationModel:
    renderer = HarmonicRenderer(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        n_mels=args.n_mels,
        num_harmonics=args.num_harmonics,
        sigma_bins=args.sigma_bins,
        fmin=args.fmin,
        fmax=args.fmax,
        basis_normalize=args.basis_normalize,
    )
    model = ContinuationModel(
        renderer=renderer,
        vocab_size=vocab_size,
        pad_id=args.pad_id,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        token_layers=args.token_layers,
        max_frames=max_frames,
        max_tokens=max_tokens,
        ff_multiplier=args.ff_multiplier,
    )
    return model.to(device)


def make_grad_scaler(device: torch.device, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled and device.type == "cuda")
    return torch.cuda.amp.GradScaler(enabled=enabled and device.type == "cuda")


def make_autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=True)
        return torch.cuda.amp.autocast(enabled=True)
    return contextlib.nullcontext()


def save_checkpoint(
    path: Path,
    *,
    model: ContinuationModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    best_val: float,
    args: argparse.Namespace,
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_val": best_val,
        "args": vars(args),
    }
    torch.save(payload, path)


def append_metrics(log_path: Path, payload: dict[str, Any]) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_epoch(
    *,
    model: ContinuationModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    device: torch.device,
    lambda_ent: float,
    lambda_tv: float,
    lambda_harm: float,
    grad_clip: float,
    amp_enabled: bool,
    phase: str,
    epoch: int,
    log_every: int,
) -> dict[str, float]:
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    metric_sums = {
        "loss": 0.0,
        "mel_loss": 0.0,
        "entropy_loss": 0.0,
        "tv_loss": 0.0,
        "harm_loss": 0.0,
    }
    batch_count = 0
    start_time = time.time()

    for step, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)
        batch["mel_center_freqs"] = model.renderer.mel_center_freqs

        with torch.set_grad_enabled(is_train):
            with make_autocast_context(device, amp_enabled):
                outputs = model(
                    mel=batch["mel"],
                    tokens=batch["tokens"],
                    time_mask=batch["time_mask"],
                    token_mask=batch["token_mask"],
                    known_mask=batch["known_mask"],
                )
                losses = compute_continuation_losses(
                    outputs,
                    batch,
                    lambda_ent=lambda_ent,
                    lambda_tv=lambda_tv,
                    lambda_harm=lambda_harm,
                )

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(losses["loss"]).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

        for name in metric_sums:
            metric_sums[name] += float(losses[name].detach().item())
        batch_count += 1

        if is_train and (step % log_every == 0 or step == len(loader)):
            elapsed = time.time() - start_time
            avg_loss = metric_sums["loss"] / max(batch_count, 1)
            print(
                f"[{phase}] epoch={epoch} step={step}/{len(loader)} "
                f"loss={avg_loss:.6f} elapsed={elapsed:.1f}s"
            )

    if batch_count == 0:
        raise RuntimeError(f"No batches were produced for phase={phase}.")

    return {name: value / batch_count for name, value in metric_sums.items()}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)

    train_dataset = PairedMelTokenDataset(
        args.train_manifest,
        n_mels=args.n_mels,
        pad_id=args.pad_id,
        default_prefix_ratio=args.default_prefix_ratio,
    )
    val_dataset = (
        PairedMelTokenDataset(
            args.val_manifest,
            n_mels=args.n_mels,
            pad_id=args.pad_id,
            default_prefix_ratio=args.default_prefix_ratio,
        )
        if args.val_manifest is not None
        else None
    )
    vocab_size = maybe_infer_vocab_size(args, train_dataset, val_dataset)
    max_frames = max(train_dataset.max_frames, val_dataset.max_frames if val_dataset is not None else 0)
    max_tokens = max(train_dataset.max_tokens, val_dataset.max_tokens if val_dataset is not None else 0)

    train_loader, train_sampler = make_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        bucket_size_multiplier=args.bucket_size_multiplier,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )
    if val_dataset is not None:
        val_loader, val_sampler = make_loader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            bucket_size_multiplier=args.bucket_size_multiplier,
            seed=args.seed,
            pin_memory=device.type == "cuda",
        )
    else:
        val_loader = None
        val_sampler = None

    model = build_model(
        args,
        vocab_size=vocab_size,
        max_frames=max_frames,
        max_tokens=max_tokens,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_grad_scaler(device, args.amp)

    config_path = args.output_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump({**vars(args), "vocab_size": vocab_size}, handle, ensure_ascii=False, indent=2, default=str)

    metrics_path = args.output_dir / "metrics.jsonl"
    best_val = math.inf

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            lambda_ent=args.lambda_ent,
            lambda_tv=args.lambda_tv,
            lambda_harm=args.lambda_harm,
            grad_clip=args.grad_clip,
            amp_enabled=args.amp,
            phase="train",
            epoch=epoch,
            log_every=args.log_every,
        )
        print(
            f"[train] epoch={epoch} "
            f"loss={train_metrics['loss']:.6f} mel={train_metrics['mel_loss']:.6f}"
        )

        record: dict[str, Any] = {"epoch": epoch, "phase": "train", **train_metrics}

        if val_loader is not None:
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)
            with torch.no_grad():
                val_metrics = run_epoch(
                    model=model,
                    loader=val_loader,
                    optimizer=None,
                    scaler=scaler,
                    device=device,
                    lambda_ent=args.lambda_ent,
                    lambda_tv=args.lambda_tv,
                    lambda_harm=args.lambda_harm,
                    grad_clip=args.grad_clip,
                    amp_enabled=args.amp,
                    phase="val",
                    epoch=epoch,
                    log_every=args.log_every,
                )
            print(f"[val] epoch={epoch} loss={val_metrics['loss']:.6f} mel={val_metrics['mel_loss']:.6f}")
            record["val"] = val_metrics
            metric_for_best = val_metrics["loss"]
        else:
            metric_for_best = train_metrics["loss"]

        append_metrics(metrics_path, record)

        latest_path = args.output_dir / "latest.pt"
        save_checkpoint(
            latest_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            best_val=best_val,
            args=args,
        )

        if metric_for_best < best_val:
            best_val = metric_for_best
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_val=best_val,
                args=args,
            )

        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(
                args.output_dir / f"epoch_{epoch:04d}.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                best_val=best_val,
                args=args,
            )


if __name__ == "__main__":
    main()
