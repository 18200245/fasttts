"""Huấn luyện: acoustic model (teacher forcing) và vocoder tham chiếu (GAN).

Luồng chi tiết: `docs/MODEL_FLOW.md` §4–§5; cảnh báo alignment: `docs/TRAINING.md`.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from vifasttts.frontend.vocab import VOCAB_HASH, VOCAB_VERSION


def set_seed(seed: int) -> None:
    """Cố định seed cho random/numpy/torch (kể cả CUDA) để tái lập thí nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _mel_hash(config: dict) -> str:
    """Hash biểu diễn mel (canonical) để ghi vào checkpoint — rev.5 §1a."""
    from vifasttts.data.features import canonical_mel_config, mel_config_hash

    return mel_config_hash(canonical_mel_config(config))


def _build_loaders(
    config: dict[str, Any],
    train_manifest: str,
    val_manifest: str,
    training: dict[str, Any],
    cache_dir: str | None = None,
    *,
    is_ipa: bool = False,
    world_size: int = 1,
    rank: int = 0,
    pin_memory: bool = False,
):
    """Dựng DataLoader train/val (hỗ trợ DDP + pin_memory); chỉ rank 0 tính trước cache."""
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    from vifasttts.data.cache import precompute_features
    from vifasttts.data.dataset import TtsDataset, collate_batch

    if cache_dir is not None:
        if rank == 0:
            # Tính trước ở rank 0 để tránh tranh chấp ghi cache giữa các tiến trình/worker.
            precompute_features(train_manifest, config, cache_dir)
            precompute_features(val_manifest, config, cache_dir)
        if world_size > 1:
            import torch.distributed as dist

            if dist.is_initialized():
                dist.barrier()
    if is_ipa:
        from vifasttts.data.dataset_ipa import IpaDataset, collate_ipa_batch

        train_dataset = IpaDataset(train_manifest, config, cache_dir=cache_dir)
        val_dataset = IpaDataset(val_manifest, config, cache_dir=cache_dir, min_tokens=1)
        collate_fn = collate_ipa_batch
    else:
        train_dataset = TtsDataset(train_manifest, config, cache_dir=cache_dir)
        val_dataset = TtsDataset(val_manifest, config, cache_dir=cache_dir)
        collate_fn = collate_batch
    if len(train_dataset) == 0:
        raise ValueError("train manifest rỗng")
    if len(val_dataset) == 0:
        raise ValueError("val manifest rỗng")
    batch_size = int(training.get("batch_size", 16))
    num_workers = int(training.get("num_workers", 0))
    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, train_sampler


def _to_device(batch: dict[str, Any], device):
    """Chuyển tensor trong batch lên thiết bị; thêm `tone_ids` khi có 7 kênh âm tiết."""
    import torch
    moved = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    if moved["features"].size(-1) > 4:
        moved["tone_ids"] = moved["features"][..., 4]
    return moved


def _run_validation(model, loader, config, device, max_batches: int = 0) -> float:
    """Chạy validation không backward; trả loss trung bình (model về lại train()).

    `max_batches > 0` giới hạn số batch (MPS: validation dài làm bộ nhớ Metal phình
    → giới hạn + `empty_cache` định kỳ để không OOM).
    """
    import torch

    from vifasttts.losses import acoustic_losses

    model.eval()
    total_loss, batches = 0.0, 0
    weights = config.get("loss_weights", {})
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch, device)
            outputs = model(batch["features"], durations=batch["spans"], input_lengths=batch["syllable_lengths"])
            loss, _ = acoustic_losses(outputs, batch, weights)
            total_loss += float(loss.item())
            batches += 1
            if device.type == "mps" and batches % 100 == 0:
                torch.mps.empty_cache()
            if max_batches and batches >= max_batches:
                break
    if device.type == "mps":
        torch.mps.empty_cache()
    model.train()
    return total_loss / max(1, batches)


def _resolve_cache_dir(training: dict[str, Any], out: Path) -> str | None:
    """cache_dir tường minh, hoặc bật `cache_features: true` -> mặc định trong run."""
    cache_dir = training.get("cache_dir")
    if cache_dir:
        return str(cache_dir)
    if training.get("cache_features", False):
        return str(out / "feature_cache")
    return None


def _load_sample_vocoder(config: dict[str, Any], training: dict[str, Any]) -> Any | None:
    """Nạp Vocos pretrained trên CPU để xuất WAV kiểm tra mỗi epoch (None → fallback Griffin-Lim)."""
    ckpt_path = training.get("sample_vocoder_checkpoint")
    if not ckpt_path:
        return None
    candidate = Path(str(ckpt_path))
    if not candidate.exists():
        print(f"Cảnh báo: không thấy sample_vocoder_checkpoint={candidate}, dùng Griffin-Lim thay thế.")
        return None
    from vifasttts.models.vocos import VocosGenerator, load_vocos_pretrained

    mel_cfg = config["mel"]
    vocoder = VocosGenerator(
        n_mels=int(mel_cfg["n_mels"]),
        n_fft=int(mel_cfg["n_fft"]),
        hop_length=int(mel_cfg["hop_length"]),
        stats_path=mel_cfg.get("normalize_path"),
    )
    load_vocos_pretrained(vocoder, str(candidate))
    vocoder.eval()
    return vocoder


def _mel_to_wav_numpy(mel_np: np.ndarray, config: dict[str, Any], vocoder: Any | None) -> np.ndarray:
    """Chuyển mel `[T, n_mels]` sang waveform float32 1D (ưu tiên Vocos, fallback Griffin-Lim)."""
    if vocoder is not None:
        import torch

        with torch.no_grad():
            wav = vocoder(torch.from_numpy(mel_np).unsqueeze(0).float())[0].cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32)
    else:
        import librosa

        mel_cfg = config["mel"]
        mel_raw = mel_np
        stats_path = mel_cfg.get("normalize_path")
        if stats_path and Path(str(stats_path)).exists():
            stats = json.loads(Path(str(stats_path)).read_text(encoding="utf-8"))
            mean = np.asarray(stats["mean"], dtype=np.float32)
            std = np.asarray(stats["std"], dtype=np.float32)
            mel_raw = mel_raw * std + mean
        mag = np.exp(np.clip(mel_raw.T, -16.0, 10.0))
        norm = None if str(mel_cfg.get("norm", "slaney")).lower() == "none" else "slaney"
        n_fft = int(mel_cfg["n_fft"])
        hop_length = int(mel_cfg["hop_length"])
        win_length = int(mel_cfg["win_length"])
        mel_basis = librosa.filters.mel(
            sr=int(config.get("sample_rate", 24000)),
            n_fft=n_fft,
            n_mels=int(mel_cfg["n_mels"]),
            fmin=float(mel_cfg.get("f_min", 0)),
            fmax=float(mel_cfg.get("f_max", 12000)),
            norm=norm,
        )
        # Dùng pseudo-inverse nhanh thay nnls để fallback không làm chậm vòng train
        stft_mag = np.maximum(np.linalg.pinv(mel_basis) @ mag, 0.0).astype(np.float32)
        wav = librosa.griffinlim(
            stft_mag,
            n_iter=16,
            hop_length=hop_length,
            win_length=win_length,
        ).astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0.99:
        wav = wav * (0.98 / peak)
    return wav


def _save_epoch_sample(
    model: Any,
    config: dict[str, Any],
    device: Any,
    out: Path,
    epoch: int,
    step: int,
    *,
    sample_text: str,
    is_ipa: bool,
    vocoder: Any | None,
) -> Path | None:
    """Tổng hợp và lưu 1 file WAV mẫu cuối mỗi epoch vào `<out>/samples/`."""
    import soundfile as sf
    import torch

    if is_ipa:
        from vifasttts.frontend.sea_g2p_frontend import encode_text_ipa

        _, _, ids = encode_text_ipa(sample_text)
        if not ids:
            return None
        features = torch.tensor([ids], dtype=torch.long, device=device)
    else:
        from vifasttts.frontend.pipeline import parse_text
        from vifasttts.frontend.vocab import ComponentVocabs

        items = parse_text(sample_text, resolve_oov=True)
        if not items:
            return None
        vocabs = ComponentVocabs.default()
        features = torch.tensor([[vocabs.encode(item) for item in items]], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if is_ipa:
                outputs = model(features, speed=torch.tensor([1.0], dtype=torch.float32, device=device))
            else:
                outputs = model(features)
            mel_np = outputs["mel"][0].detach().float().cpu().numpy()
    finally:
        if was_training:
            model.train()

    # Giới hạn tối đa 2000 frame (~21 s @ 24 kHz) để duration chưa hội tụ ở epoch đầu không gây chậm
    if mel_np.shape[0] > 2000:
        mel_np = mel_np[:2000]
    wav = _mel_to_wav_numpy(mel_np, config, vocoder)
    sample_dir = out / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    wav_path = sample_dir / f"epoch_{epoch:04d}_step_{step:06d}.wav"
    sf.write(str(wav_path), wav, int(config.get("sample_rate", 24000)), subtype="PCM_16")
    print(f"epoch {epoch} (step {step}): đã lưu mẫu âm thanh -> {wav_path}")
    return wav_path


def _learning_rate(step: int, warmup: int, steps: int, base_lr: float,
                   schedule: str = "constant", min_ratio: float = 0.05,
                   decay_steps: int | None = None) -> float:
    """LR theo bước: warmup tuyến tính → hằng số hoặc cosine giảm dần.

    - `constant`: warmup rồi giữ `base_lr` (mặc định, hành vi cũ).
    - `cosine`: sau warmup giảm cos từ `base_lr` xuống `base_lr × min_ratio`
      tại bước `decay_steps` (mặc định = `steps`) — quan trọng khi chạy theo khối:
      `steps` là mốc cuối CỦA KHỐI, còn `decay_steps` là mốc cuối TOÀN CỤC.
    """
    total = int(decay_steps) if decay_steps else int(steps)
    if step <= warmup:
        return base_lr * max(1e-8, step / max(1, warmup))
    if schedule != "cosine":
        return base_lr
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    factor = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * factor


def _sub_discriminator_weights(discriminator: Any, mrd_weight: Any) -> list[float] | None:
    """Trọng số từng sub-discriminator khi train vocoder: MPD 1.0, MRD `mrd_weight`.

    Vocos gốc dùng `mrd_loss_coeff = 0.1`; None (mặc định) giữ hành vi cũ (đều 1.0).
    """
    if mrd_weight is None:
        return None
    mpd = getattr(discriminator, "mpd", None)
    mrd = getattr(discriminator, "mrd", None)
    if mpd is None or mrd is None:
        return None
    return [1.0] * len(mpd.discriminators) + [float(mrd_weight)] * len(mrd.discriminators)


def _pretrained_sha256(vocoder_training: dict[str, Any]) -> str | None:
    """sha256 của checkpoint pretrained (nếu có) — ghi vào checkpoint fine-tune để truy vết.

    Nếu config ghi `pretrained_sha256` thì bắt buộc khớp file (phát hiện tải nhầm/gãy).
    """
    path = vocoder_training.get("pretrained_path")
    if not path:
        return None
    candidate = Path(str(path))
    if not candidate.exists():
        return None
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    expected = str(vocoder_training.get("pretrained_sha256", "") or "")
    if expected and expected != digest:
        raise ValueError(
            f"pretrained_sha256 không khớp: config {expected[:12]}… vs file {digest[:12]}… ({candidate})"
        )
    return digest


def _resume_history_state(path: Path) -> tuple[float, int]:
    """Đọc `history.csv` để khôi phục (best_val, số lần val không cải thiện).

    Cần cho early-stop khi chạy theo khối: mỗi khối là tiến trình mới nhưng phải
    "nhớ" val của các khối trước để đếm đúng số lần chững.
    """
    if not path.exists():
        return float("inf"), 0
    best, no_improve = float("inf"), 0
    try:
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
    except OSError:
        return float("inf"), 0
    for row in rows[1:]:
        if len(row) < 4:
            continue
        try:
            val = float(row[3])
        except ValueError:
            continue
        if val < best:
            best, no_improve = val, 0
        else:
            no_improve += 1
    return best, no_improve


def train_reference(
    config: dict,
    train_manifest: str,
    val_manifest: str,
    output: str,
    *,
    max_steps: int | None = None,
    resume: str | None = None,
    warm_start_vi: str | None = None,
) -> None:
    """Vòng huấn luyện acoustic model tham chiếu (`v1_syl` hoặc `ipa_phoneme`).

    Yêu cầu manifest có audio_path trỏ tới WAV 24 kHz (trường "durations"
    tùy chọn từ forced alignment). Mel/energy/F0 được trích tại chỗ; nếu
    chưa có alignment, duration chia đều theo frame và được ghi rõ trong
    docs/TRAINING.md — đó là placeholder, không phải chất lượng production.
    """
    from vifasttts.config import validate_config

    validate_config(config, "acoustic")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Cần cài extra 'train' (torch) để huấn luyện") from exc

    from torch.optim import AdamW

    from vifasttts.frontend.vocab import ComponentVocabs
    from vifasttts.losses import acoustic_losses
    from vifasttts.models.factory import ARCH_IPA, ARCH_V1, warm_start_ipa_from_vi
    from vifasttts.models.ipa_phoneme import ViFastTtsIpaModel
    from vifasttts.models.vifasttts import ViFastTtsModel

    training: dict[str, Any] = dict(config.get("training", {}))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = world_size > 1 and torch.cuda.is_available()
    is_main = (not use_ddp) or (rank == 0)

    dist_mod = None
    if use_ddp:
        import torch.distributed as dist

        dist_mod = dist
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        from vifasttts.device import resolve_device

        device = torch.device(resolve_device(training.get("device", "auto")))

    try:
        set_seed(int(config.get("seed", 42)) + rank)
        out = Path(output)
        if is_main:
            out.mkdir(parents=True, exist_ok=True)
        for path in (train_manifest, val_manifest):
            if not Path(path).exists():
                raise FileNotFoundError(path)
        if is_main:
            (out / "resolved_config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        is_ipa = str(config.get("model", {}).get("arch", ARCH_V1)).strip() == ARCH_IPA
        if is_ipa:
            from vifasttts.frontend.sea_g2p_frontend import (
                IPA_VOCAB_HASH,
                IPA_VOCAB_VERSION,
                IpaVocabs,
            )

            raw_model: Any = ViFastTtsIpaModel(config, IpaVocabs.default().sizes())
            arch_name = ARCH_IPA
            vocab_version = IPA_VOCAB_VERSION
            vocab_hash_value = IPA_VOCAB_HASH
        else:
            vocabs = ComponentVocabs.default()
            sizes = [
                len(vocabs.onset), len(vocabs.medial), len(vocabs.nucleus),
                len(vocabs.coda), len(vocabs.tone), len(vocabs.boundary), len(vocabs.punctuation),
            ]
            raw_model = ViFastTtsModel(config, sizes)
            arch_name = ARCH_V1
            vocab_version = VOCAB_VERSION
            vocab_hash_value = VOCAB_HASH

        raw_model.to(device)
        raw_model.train()

        train_loader, val_loader, train_sampler = _build_loaders(
            config, train_manifest, val_manifest, training,
            cache_dir=_resolve_cache_dir(training, out), is_ipa=is_ipa,
            world_size=world_size if use_ddp else 1,
            rank=rank if use_ddp else 0,
            pin_memory=(device.type == "cuda"),
        )
        start_step = 0
        resume_state: dict[str, Any] | None = None
        if resume:
            resume_state = torch.load(resume, map_location=device, weights_only=False)
            raw_model.load_state_dict(resume_state["model"])
            start_step = int(resume_state.get("step", 0))
            if is_main:
                print(f"Tiếp tục từ {resume} (bước {start_step})")
        elif warm_start_vi and is_ipa:
            ckpt_vi = torch.load(warm_start_vi, map_location=device, weights_only=False)
            report = warm_start_ipa_from_vi(raw_model, ckpt_vi)
            if is_main:
                print(
                    f"Warm-start IPA từ {warm_start_vi}: nạp {len(report['loaded'])} tensor, "
                    f"bỏ qua {len(report['skipped'])}"
                )

        if use_ddp:
            from torch.nn.parallel import DistributedDataParallel

            model: Any = DistributedDataParallel(
                raw_model, device_ids=[local_rank], output_device=local_rank
            )
            if is_main:
                print(f"DDP đang chạy trên {world_size} GPU (batch/GPU={training.get('batch_size', 16)})")
        else:
            model = raw_model

        optimizer = AdamW(
            model.parameters(),
            lr=float(training.get("learning_rate", 2e-4)),
            weight_decay=float(training.get("weight_decay", 1e-4)),
        )
        if resume and resume_state is not None and "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])

        steps = max_steps if max_steps is not None else int(training.get("max_steps", 100_000))
        warmup = max(1, int(training.get("warmup_steps", 1000)))
        grad_clip = float(training.get("grad_clip", 1.0))
        log_every = int(training.get("log_every", 50))
        validate_every = int(training.get("validate_every", 2000))
        save_every = int(training.get("save_every", 5000))
        base_lr = float(training.get("learning_rate", 2e-4))
        lr_schedule = str(training.get("lr_schedule", "constant")).lower()
        lr_min_ratio = float(training.get("min_lr_ratio", 0.05))
        lr_decay_steps = int(training.get("lr_decay_steps", 0)) or None
        use_amp = bool(training.get("mixed_precision", False)) and device.type == "cuda"
        weights = config.get("loss_weights", {})

        early_stop_patience = int(training.get("early_stop_patience", 0))
        sample_every_epoch = bool(training.get("sample_every_epoch", False))
        sample_text = str(training.get("sample_text", "")).strip()
        sample_vocoder = (
            _load_sample_vocoder(config, training)
            if (is_main and sample_every_epoch and sample_text)
            else None
        )

        history_path = out / "history.csv"
        append_history = bool(resume) and history_path.exists() and history_path.stat().st_size > 0
        best_val = float("inf")
        no_improve = 0
        epoch = 0
        if resume:
            if resume_state is not None:
                best_val = float(resume_state.get("best_val", float("inf")))
                epoch = int(resume_state.get("epoch", 0))
            if is_main:
                hist_best, no_improve = _resume_history_state(history_path)
                best_val = min(best_val, hist_best)
        step = start_step
        started = time.perf_counter()
        early_stopped = False
        history_ctx = (
            history_path.open("a" if append_history else "w", encoding="utf-8", newline="")
            if is_main
            else contextlib.nullcontext(None)
        )
        with history_ctx as history:
            writer = csv.writer(history) if history is not None else None
            if writer is not None and not append_history:
                writer.writerow(["step", "train_total", "train_mel", "val_total"])
            while step < steps:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                for batch in train_loader:
                    step += 1
                    lr = _learning_rate(step, warmup, steps, base_lr, lr_schedule, lr_min_ratio,
                                        decay_steps=lr_decay_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    batch = _to_device(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        outputs = model(
                            batch["features"],
                            durations=batch["spans"],
                            input_lengths=batch["syllable_lengths"],
                        )
                    loss, parts = acoustic_losses(outputs, batch, weights)
                    loss.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

                    if is_main and step % log_every == 0:
                        speed = (time.perf_counter() - started) / max(1, step - start_step)
                        mps_mem = (f" mps={torch.mps.driver_allocated_memory() / 2**30:.1f}G"
                                   if device.type == "mps" else "")
                        print(f"step {step}: loss={loss.detach().item():.4f} mel={parts['mel'].detach().item():.4f} "
                              f"lr={lr:.2e} ({speed:.3f}s/bước){mps_mem}")
                    if device.type == "mps" and step % 500 == 0:
                        torch.mps.empty_cache()
                    if step % validate_every == 0:
                        if is_main:
                            val_loss = _run_validation(
                                raw_model, val_loader, config, device,
                                max_batches=int(training.get("validate_batches", 0)),
                            )
                            if device.type == "mps":
                                torch.mps.empty_cache()
                            print(f"step {step}: val={val_loss:.4f}")
                            if writer is not None and history is not None:
                                writer.writerow([step, float(loss), float(parts["mel"]), val_loss])
                                history.flush()
                            state = {
                                "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                                "config": config, "step": step, "epoch": epoch, "best_val": best_val,
                                "arch": arch_name, "mel_hash": _mel_hash(config),
                                "vocab_version": vocab_version, "vocab_hash": vocab_hash_value,
                            }
                            torch.save(state, out / "last.pt")
                            if val_loss < best_val:
                                best_val = val_loss
                                no_improve = 0
                                torch.save(state, out / "best.pt")
                            else:
                                no_improve += 1
                            if early_stop_patience and no_improve >= early_stop_patience:
                                (out / "early_stop.json").write_text(json.dumps({
                                    "step": step, "best_val": best_val,
                                    "no_improve": no_improve, "patience": early_stop_patience,
                                }, ensure_ascii=False), encoding="utf-8")
                                print(f"Dừng sớm: val không cải thiện {no_improve} mốc liên tiếp "
                                      f"(patience={early_stop_patience}), best_val={best_val:.4f}")
                                early_stopped = True
                        if use_ddp and dist_mod is not None:
                            flag = torch.tensor(int(early_stopped), device=device)
                            dist_mod.broadcast(flag, src=0)
                            early_stopped = bool(flag.item())
                        if early_stopped:
                            break
                    elif is_main and step % save_every == 0:
                        torch.save({
                            "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                            "config": config, "step": step, "epoch": epoch, "best_val": best_val,
                            "arch": arch_name, "mel_hash": _mel_hash(config),
                            "vocab_version": vocab_version, "vocab_hash": vocab_hash_value,
                        }, out / "last.pt")
                    if early_stopped or step >= steps:
                        break
                if is_main and sample_every_epoch and sample_text:
                    _save_epoch_sample(
                        raw_model, config, device, out, epoch, step,
                        sample_text=sample_text, is_ipa=is_ipa, vocoder=sample_vocoder,
                    )
                if use_ddp and dist_mod is not None:
                    dist_mod.barrier()
                if early_stopped:
                    break
        if is_main:
            torch.save({
                "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                "config": config, "step": step, "epoch": epoch, "best_val": best_val,
                "arch": arch_name, "mel_hash": _mel_hash(config),
                "vocab_version": vocab_version, "vocab_hash": vocab_hash_value,
            }, out / "last.pt")
            print(f"Đã huấn luyện {step} bước, checkpoint tại {out}/last.pt")
    finally:
        if use_ddp and dist_mod is not None and dist_mod.is_initialized():
            dist_mod.destroy_process_group()


def train_vocoder_reference(
    config: dict,
    manifest: str,
    output: str,
    *,
    max_steps: int | None = None,
    vocoder_checkpoint: str | None = None,
    resume: str | None = None,
    seed: int | None = None,
    lr_scale: float = 1.0,
) -> None:
    """Huấn luyện vocoder tham chiếu: iSTFTNetLite + MPD-lite.

    Loss generator = mel L1 + feature matching + adversarial (tinh thần
    HiFi-GAN). Checkpoint lưu khóa `vocoder` để `synthesize` dùng trực tiếp.
    Chất lượng production cần cấu hình lớn hơn — xem docs/TRAINING.md.
    """
    from vifasttts.config import validate_config

    validate_config(config, "vocoder")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Cần cài extra 'train' (torch) để huấn luyện vocoder") from exc

    from torch.optim import Adam
    from torch.utils.data import DataLoader

    from vifasttts.data.dataset import VocoderDataset, collate_vocoder_batch
    from vifasttts.data.features import extract_mel_energy_batched
    from vifasttts.models.discriminators import (
        DEFAULT_MRD_RESOLUTIONS,
        MultiPeriodDiscriminatorLite,
        MultiPeriodMultiResolutionDiscriminator,
        discriminator_loss,
        feature_matching_loss,
        generator_adversarial_loss,
        multi_resolution_stft_loss,
    )
    from vifasttts.models.istftnet import build_generator, load_generator_state

    vt: dict[str, Any] = dict(config.get("vocoder_training", {}))
    training: dict[str, Any] = dict(config.get("training", {}))
    discriminator_kind = str(vt.get("discriminator", "lite"))
    pretrained_sha256 = _pretrained_sha256(vt)
    if pretrained_sha256:
        print(f"Checkpoint pretrained sha256: {pretrained_sha256[:12]}…")
    set_seed(int(seed if seed is not None else config.get("seed", 42)))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(manifest).exists():
        raise FileNotFoundError(manifest)
    (out / "resolved_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    mel_config = dict(config["mel"])
    mel_config.setdefault("sample_rate", int(config.get("sample_rate", 24000)))
    # Vocoder độc lập với acoustic model; generator chọn theo `vocoder_training.generator`.
    generator = build_generator(vt, mel_config)
    print(f"Generator {type(generator).__name__}: "
          f"{sum(p.numel() for p in generator.parameters()) / 1e6:.2f}M tham số")
    if vocoder_checkpoint and Path(vocoder_checkpoint).exists():
        load_generator_state(generator, vocoder_checkpoint)
    resolutions_raw = vt.get("mrd_resolutions") or DEFAULT_MRD_RESOLUTIONS
    resolutions: tuple[tuple[int, int, int], ...] = tuple(
        (int(item[0]), int(item[1]), int(item[2])) for item in resolutions_raw
    )
    discriminator: torch.nn.Module
    if discriminator_kind in ("mpd_mrd", "full"):
        # Nâng cấp theo REVISION_PLAN_V2 §10: MPD đầy đủ 2/3/5/7/11 + MRD.
        discriminator = MultiPeriodMultiResolutionDiscriminator(
            periods=tuple(int(period) for period in vt.get("mpd_periods", (2, 3, 5, 7, 11))),
            channels=int(vt.get("discriminator_channels", 32)),
            resolutions=resolutions,
        )
    else:
        discriminator = MultiPeriodDiscriminatorLite(channels=int(vt.get("discriminator_channels", 16)))

    from vifasttts.device import resolve_device

    requested = vt.get("device") or training.get("device") or "auto"
    if (str(requested) == "auto" and discriminator_kind in ("mpd_mrd", "full")
            and torch.backends.mps.is_available()):
        # Đo lại sau khi nâng discriminator (MPD đầy đủ 2/3/5/7/11 + MRD): MPS nhanh
        # hơn CPU 3,8–4,7× (REVISION_PLAN_V2 §10) — kết luận "CPU nhanh hơn" đã đảo.
        print("Vocoder MPD+MRD: dùng MPS (nhanh hơn CPU khi discriminator lớn).")
        resolved = "mps"
    else:
        resolved = resolve_device(requested)
        if (resolved == "mps" and str(requested) == "auto"
                and discriminator_kind not in ("mpd_mrd", "full")):
            # Đo thực tế trên Mac Apple Silicon: vocoder discriminator nhỏ chậm hơn CPU.
            print("Ghi chú: MPS chậm hơn CPU cho vocoder discriminator nhỏ → dùng CPU "
                  "(ép bằng vocoder_training.device=mps nếu muốn).")
            resolved = "cpu"
    device = torch.device(resolved)
    generator.to(device)
    discriminator.to(device)
    generator.train()
    discriminator.train()

    dataset = VocoderDataset(manifest, config, cache_dir=_resolve_cache_dir(training, out))
    loader = DataLoader(
        dataset,
        batch_size=int(vt.get("batch_size", training.get("batch_size", 8))),
        shuffle=True,
        collate_fn=collate_vocoder_batch,
        num_workers=int(vt.get("num_workers", training.get("num_workers", 0))),
        drop_last=True,  # batch đủ → một shape duy nhất trên MPS (E4)
    )
    if len(dataset) == 0:
        raise ValueError("manifest rỗng")

    learning_rate = float(vt.get("learning_rate", training.get("learning_rate", 2e-4)))
    disc_learning_rate = float(vt.get("discriminator_learning_rate", learning_rate))
    lr_base = learning_rate * float(lr_scale)
    lr_base_d = disc_learning_rate * float(lr_scale)
    lr_schedule = str(vt.get("lr_schedule", "constant")).lower()
    lr_min_ratio = float(vt.get("lr_min_ratio", 0.05))
    lr_decay_steps = int(vt.get("lr_decay_steps", 0)) or None
    lr_warmup = int(vt.get("warmup_steps", 0))
    opt_g = Adam(generator.parameters(), lr=lr_base, betas=(0.8, 0.99))
    opt_d = Adam(discriminator.parameters(), lr=lr_base_d, betas=(0.8, 0.99))
    start_step = 0
    if resume:
        # Tiếp tục vocoder (G + D + optimizer) — xem train_reference.
        state = torch.load(resume, map_location=device, weights_only=False)
        generator.load_state_dict(state["vocoder"])
        discriminator.load_state_dict(state["discriminator"])
        if "opt_g" in state:
            opt_g.load_state_dict(state["opt_g"])
        if "opt_d" in state:
            opt_d.load_state_dict(state["opt_d"])
        start_step = int(state.get("step", 0))
        print(f"Tiếp tục vocoder từ {resume} (bước {start_step})")
    if lr_scale != 1.0:
        print(f"lr_scale={lr_scale}: G {learning_rate:.2e} → {lr_base:.2e} | D {disc_learning_rate:.2e} → {lr_base_d:.2e} "
              "(hạ tiếp nếu NaN lặp lại — E4)")
    mel_weight = float(vt.get("mel_weight", 45.0))
    fm_weight = float(vt.get("feature_matching_weight", 2.0))
    adv_weight = float(vt.get("adversarial_weight", 1.0))
    stft_weight = float(vt.get("stft_weight", 0.0))
    # E4-C: trọng số dải trầm cho MR-STFT (0 = tắt, giữ nguyên hành vi cũ).
    stft_low_hz = float(vt.get("stft_low_hz", 0.0))
    stft_low_weight = float(vt.get("stft_low_weight", 1.0))
    # Mặc định = resolutions của MRD (hành vi cũ); E4-C đặt riêng 512/1024/2048 hop 256.
    stft_resolutions: tuple[tuple[int, int, int], ...] = tuple(
        (int(item[0]), int(item[1]), int(item[2]))
        for item in (vt.get("stft_resolutions") or resolutions)
    )
    grad_clip = float(vt.get("grad_clip", 5.0))
    adv_mode = str(vt.get("adv_loss", "bce")).lower()
    d_warmup = max(0, int(vt.get("d_warmup_steps", 0)))
    sub_weights = _sub_discriminator_weights(discriminator, vt.get("mrd_weight"))
    # Loss mel của vocoder sống trong không gian của generator (Vocos: log-magnitude
    # thô, khử z nội bộ; hybrid: như config) — xem docs/VOCODER_VOCOS.md §2.
    mel_cfg_loss = generator.loss_mel_config(mel_config) if hasattr(generator, "loss_mel_config") else mel_config
    steps = max_steps if max_steps is not None else int(vt.get("max_steps", 100_000))
    log_every = int(vt.get("log_every", 50))
    save_every = int(vt.get("save_every", 5000))
    save_every = max(10, (save_every // 10) * 10)  # rev.6 §1a: bội số của 10 (chỉ lưu sau kiểm NaN)

    history_path = out / "history_vocoder.csv"
    append_history = bool(resume) and history_path.exists() and history_path.stat().st_size > 0
    best = float("inf")
    step = start_step
    started = time.perf_counter()
    finite_ok = torch.ones((), dtype=torch.bool, device=device)
    window_min = torch.full((), float("inf"), device=device)
    last_clean_loss = float("inf")

    def save_clean(state: dict, marker_loss: float) -> None:
        """Lưu checkpoint 'sạch' kiểu atomic + xoay bản cũ sang prev.pt (rev.6 §1a)."""
        state = {**state, "clean": True, "last_loss": marker_loss}
        tmp_path = out / "last.pt.tmp"
        torch.save(state, tmp_path)
        target_path = out / "last.pt"
        if target_path.exists():
            target_path.replace(out / "prev.pt")
        tmp_path.replace(target_path)
    with history_path.open("a" if append_history else "w", encoding="utf-8", newline="") as history:
        writer = csv.writer(history)
        if not append_history:
            writer.writerow(["step", "g_total", "g_adv", "g_mel", "g_stft", "d_loss"])
        while step < steps:
            for batch in loader:
                step += 1
                train_g = step > d_warmup
                lr_now = _learning_rate(step, lr_warmup, steps, lr_base, lr_schedule, lr_min_ratio,
                                        decay_steps=lr_decay_steps)
                lr_now_d = _learning_rate(step, lr_warmup, steps, lr_base_d, lr_schedule, lr_min_ratio,
                                          decay_steps=lr_decay_steps)
                for group in opt_g.param_groups:
                    group["lr"] = lr_now
                for group in opt_d.param_groups:
                    group["lr"] = lr_now_d
                real = batch["wav"].to(device)
                mel_real = batch["mel"].to(device)
                # Random crop ngắn (chuẩn GAN vocoder): giữ bước train nhanh và ổn định
                # dù clip dài 3–20 giây; crop cắt cả mel lẫn wav theo đúng hop.
                crop_frames = int(vt.get("crop_frames", 0))
                if crop_frames > 0 and mel_real.size(1) > crop_frames:
                    hop = int(mel_config["hop_length"])
                    start = random.randrange(mel_real.size(1) - crop_frames)
                    mel_real = mel_real[:, start:start + crop_frames]
                    real = real[:, start * hop:(start + crop_frames) * hop]
                if train_g:
                    fake = generator(mel_real)
                else:
                    # D warm-up: G đóng băng — sinh fake không grad (đỡ bộ nhớ/thời gian).
                    with torch.no_grad():
                        fake = generator(mel_real)
                length = min(real.size(-1), fake.size(-1))
                real_crop, fake_crop = real[..., :length], fake[..., :length]

                opt_d.zero_grad(set_to_none=True)
                real_outputs = discriminator(real_crop)
                fake_outputs = discriminator(fake_crop.detach())
                d_loss = discriminator_loss(real_outputs, fake_outputs, weights=sub_weights, mode=adv_mode)
                finite_ok = finite_ok & torch.isfinite(d_loss)  # E4: không sync mỗi bước
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), grad_clip)
                opt_d.step()

                g_loss: torch.Tensor | None = None
                g_adv: torch.Tensor | None = None
                g_fm: torch.Tensor | None = None
                g_mel: torch.Tensor | None = None
                g_stft: torch.Tensor | None = None
                if train_g:
                    opt_g.zero_grad(set_to_none=True)
                    fake_outputs = discriminator(fake_crop)
                    g_adv = generator_adversarial_loss(fake_outputs, weights=sub_weights, mode=adv_mode)
                    g_fm = feature_matching_loss(real_outputs, fake_outputs, weights=sub_weights)
                    # Loss mel sống trong không gian của generator (Vocos: log-magnitude thô,
                    # đã khử z nội bộ). stft/FFT chạy trực tiếp trên MPS được (torch 2.14).
                    mel_target = generator.denormalize(mel_real) if hasattr(generator, "denormalize") else mel_real
                    mel_fake, _ = extract_mel_energy_batched(fake_crop, mel_cfg_loss)
                    frames = min(mel_fake.size(1), mel_target.size(1))
                    g_mel = (mel_fake[:, :frames] - mel_target[:, :frames]).abs().mean()
                    g_stft = torch.zeros((), device=fake_crop.device)
                    if stft_weight > 0:
                        g_stft = multi_resolution_stft_loss(
                            fake_crop, real_crop, stft_resolutions,
                            low_hz=stft_low_hz, low_weight=stft_low_weight,
                            sample_rate=int(config.get("sample_rate", 24000)))
                    g_loss = adv_weight * g_adv + fm_weight * g_fm + mel_weight * g_mel + stft_weight * g_stft
                    finite_ok = finite_ok & torch.isfinite(g_loss)
                    window_min = torch.minimum(window_min, g_loss.detach())
                check_passed, window_value = False, float("inf")
                if step % 10 == 0:
                    # E4 + rev.6 §1a: kiểm gộp mỗi 10 bước (một sync). NaN → raise NGAY, không ghi gì;
                    # checkpoint chỉ được ghi tại bước vừa kiểm sạch.
                    window_value = float(window_min.item())
                    if not bool(finite_ok.item()):
                        raise RuntimeError(
                            f"NaN/Inf trong 10 bước gần nhất (bước {step}) — runner sẽ resume "
                            "checkpoint sạch gần nhất + đổi seed/hạ LR nếu lặp"
                        )
                    check_passed = True
                    last_clean_loss = window_value
                    finite_ok = torch.ones((), dtype=torch.bool, device=device)
                    window_min = torch.full((), float("inf"), device=device)
                if train_g:
                    assert g_loss is not None  # chỉ None khi đang ở D warm-up
                    g_loss.backward()
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), grad_clip)
                    opt_g.step()

                if step % log_every == 0:
                    speed = (time.perf_counter() - started) / max(1, step - start_step)
                    g_bits = ""
                    if g_loss is not None and g_adv is not None and g_mel is not None and g_stft is not None:
                        g_bits = (f"g={g_loss.detach().item():.4f} adv={g_adv.detach().item():.4f} "
                                  f"mel={g_mel.detach().item():.4f} stft={g_stft.detach().item():.4f} ")
                    print(f"step {step}: {g_bits}d={d_loss.detach().item():.4f} "
                          f"lr={lr_now:.2e}/{lr_now_d:.2e} ({speed:.3f}s/bước)")
                if device.type == "mps" and step % 500 == 0:
                    torch.mps.empty_cache()  # E2: thưa hơn để tái dùng buffer
                if (check_passed and window_value < float("inf")
                        and (step % save_every == 0 or window_value < best)):
                    best = min(best, window_value)
                    save_clean({"vocoder": generator.state_dict(), "discriminator": discriminator.state_dict(),
                                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                                "config": config, "step": step, "mel_hash": _mel_hash(config),
                                "pretrained_sha256": pretrained_sha256},
                               marker_loss=window_value)
                    writer.writerow([step, window_value,
                                     float(g_adv.detach().item()) if g_adv is not None else 0.0,
                                     float(g_mel.detach().item()) if g_mel is not None else 0.0,
                                     float(g_stft.detach().item()) if g_stft is not None else 0.0,
                                     float(d_loss.detach().item())])
                    history.flush()
                if step >= steps:
                    break
    if device.type == "mps":
        torch.mps.empty_cache()
    if bool(finite_ok.item()):
        finish_loss = last_clean_loss if last_clean_loss < float("inf") else (best if best < float("inf") else 0.0)
        save_clean({"vocoder": generator.state_dict(), "discriminator": discriminator.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "config": config, "step": step, "mel_hash": _mel_hash(config),
                    "pretrained_sha256": pretrained_sha256},
                   marker_loss=finish_loss)
        print(f"Đã huấn luyện vocoder {step} bước, checkpoint sạch tại {out}/last.pt")
    else:
        print(f"Cửa sổ hiện tại có NaN/Inf — KHÔNG lưu cuối, giữ checkpoint sạch gần nhất ({out}/last.pt)")
