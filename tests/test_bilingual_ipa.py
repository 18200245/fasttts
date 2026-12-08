"""Unit test cho nhánh song ngữ Anh–Việt (`sea-g2p` + `arch="ipa_phoneme"`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from vifasttts.config import load_config
from vifasttts.data.manifest_ipa import (
    build_ipa_manifest,
    export_mfa_dictionary,
    ipa_coverage_report,
    split_ipa_manifest,
)
from vifasttts.export import export_onnx
from vifasttts.frontend.sea_g2p_frontend import (
    IPA_VOCAB_HASH,
    IPA_VOCAB_VERSION,
    IpaVocabs,
    encode_text_ipa,
    tokenize_ipa_string,
    verify_ipa_vocab_hash,
)
from vifasttts.frontend.vocab import ComponentVocabs
from vifasttts.models.factory import (
    ARCH_IPA,
    ARCH_V2,
    build_model,
    warm_start_ipa_from_vi,
)
from vifasttts.runtime.onnx_engine import OnnxAcousticModel
from vifasttts.train import train_reference

sea_g2p = pytest.importorskip("sea_g2p")


def _tiny_ipa_config() -> dict:
    """Config siêu nhỏ cho test nhanh trên CPU (nhưng đủ mọi khoá bắt buộc)."""
    return {
        "project": "ViFastTts",
        "seed": 42,
        "language": "vi-en",
        "sample_rate": 24000,
        "mel": {
            "n_fft": 1024,
            "win_length": 1024,
            "hop_length": 256,
            "n_mels": 100,
            "f_min": 0,
            "f_max": 12000,
            "norm": "none",
            "log_magnitude": True,
            "log_floor": 1e-7,
            "log_floor_mode": "clamp",
        },
        "f0": {"method": "autocorr", "f_min": 70, "f_max": 400, "interpolate": True},
        "model": {
            "arch": ARCH_IPA,
            "component_dim": 16,
            "hidden_size": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "attention_heads": 2,
            "ffn_size": 64,
            "conv_kernel_size": 5,
            "dropout": 0.0,
            "duration_layers": 1,
            "variance_layers": 1,
            "use_phonation": False,
            "use_postnet": True,
        },
        "training": {
            "batch_size": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "max_steps": 2,
            "warmup_steps": 1,
            "log_every": 1,
            "validate_every": 2,
            "save_every": 2,
            "num_workers": 0,
            "mixed_precision": False,
            "device": "cpu",
            "cache_features": False,
        },
        "loss_weights": {
            "mel": 1.0,
            "mel_pre": 0.2,
            "duration": 1.0,
            "f0": 1.0,
            "vuv": 0.5,
            "energy": 1.0,
        },
    }


def test_tokenize_ipa_preserves_multichar_prosody_and_boundary() -> None:
    """Ký hiệu ghép (`t̪`, `tʃ`, `aː`, `ɜː`), trọng âm/thanh và dấu câu phải giữ nguyên vẹn."""
    tokens = tokenize_ipa_string("t̪ˈoj tʃˈaː2w, wˈɜːld!")
    phonemes = [t.phoneme for t in tokens]
    assert "t̪" in phonemes
    assert "tʃ" in phonemes
    assert "aː" in phonemes
    assert "ɜː" in phonemes
    assert tokens[1].prosody == "STRESS_1"
    # Thanh 2 gắn vào nguyên âm aː trước w
    a_long = next(t for t in tokens if t.phoneme == "aː")
    assert a_long.prosody == "TONE_2"
    # Dấu phẩy gắn vào cuối cụm chào, dấu chấm than gắn vào cuối cụm world
    assert any(t.boundary == "COMMA" for t in tokens)
    assert tokens[-1].boundary == "EXCLAMATION"


def test_encode_text_ipa_bilingual_zero_unk() -> None:
    """Câu song ngữ Việt–Anh chuẩn không sinh token `<UNK>` và hash vocab ổn định."""
    vocabs = IpaVocabs.default()
    unk_id = vocabs.phoneme["<UNK>"]
    ipa, tokens, ids = encode_text_ipa("Xin chào, tôi đang test <en>machine learning</en> trên Python!")
    assert ipa
    assert len(tokens) == len(ids) > 10
    assert all(triple[0] != unk_id for triple in ids)
    verify_ipa_vocab_hash({"vocab_hash": IPA_VOCAB_HASH}, "test")
    with pytest.raises(ValueError):
        verify_ipa_vocab_hash({"vocab_hash": "0000deadbeef"}, "test")


def test_manifest_ipa_3col_format_and_mfa_dict(tmp_path: Path) -> None:
    """Hỗ trợ đúng định dạng `file.wav|ngochuyen|<text>`, chia train/val và xuất từ điển MFA."""
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    sr = 24000
    for i in range(4):
        sf.write(wav_dir / f"utt_{i}.wav", np.zeros(sr // 2, dtype=np.float32), sr)

    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "file|speaker|text\n"
        "utt_0.wav|ngochuyen|Xin chào Việt Nam.\n"
        "utt_1.wav|ngochuyen|Hello world from Kaggle!\n"
        "utt_2.wav|ngochuyen|Hôm nay trời đẹp và sunny.\n"
        "utt_3.wav|ngochuyen|Deep learning với PyTorch rất nhanh.\n",
        encoding="utf-8",
    )
    out_all = tmp_path / "all.jsonl"
    stats = build_ipa_manifest(meta, wav_dir, out_all)
    assert stats["written"] == 4
    assert stats["unk_tokens"] == 0

    first_row = json.loads(out_all.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["id"] == "utt_0"
    assert first_row["speaker"] == "ngochuyen"
    assert first_row["vocab_version"] == IPA_VOCAB_VERSION

    split = split_ipa_manifest(out_all, tmp_path / "train.jsonl", tmp_path / "val.jsonl", val_ratio=0.25, seed=42)
    assert split["train"] == 3 and split["val"] == 1

    mfa_dict = tmp_path / "dict.txt"
    d_stats = export_mfa_dictionary(out_all, mfa_dict)
    assert d_stats["written_entries"] >= 10
    assert "\t" in mfa_dict.read_text(encoding="utf-8").splitlines()[0]

    cov = ipa_coverage_report(out_all)
    assert cov["rows"] == 4 and cov["unk_tokens"] == 0


def test_warm_start_ipa_from_v2_copies_backbone_exact() -> None:
    """Warm-start từ `v2_slot5` sang `ipa_phoneme` phải copy đúng trọng số encoder/decoder/mel/postnet."""
    cfg = _tiny_ipa_config()
    vi_vocabs = ComponentVocabs.default()
    vi_sizes = [
        len(vi_vocabs.onset), len(vi_vocabs.medial), len(vi_vocabs.nucleus),
        len(vi_vocabs.coda), len(vi_vocabs.tone), len(vi_vocabs.boundary), len(vi_vocabs.punctuation),
    ]
    model_v2 = build_model(cfg, vi_sizes, arch=ARCH_V2)
    model_ipa = build_model(cfg, IpaVocabs.default().sizes(), arch=ARCH_IPA)

    report = warm_start_ipa_from_vi(model_ipa, {"model": model_v2.state_dict()})
    assert len(report["loaded"]) > 10
    assert not report["skipped"]
    assert torch.equal(model_ipa.mel.weight, model_v2.mel.weight)
    assert torch.equal(
        model_ipa.encoder.blocks[0].ff1[0].weight,
        model_v2.encoder.blocks[0].ff1[0].weight,
    )


def test_train_export_and_onnx_parity_ipa(tmp_path: Path) -> None:
    """End-to-end: train 2 bước IPA -> export ONNX -> nạp OnnxAcousticModel -> khớp PyTorch < 1e-4."""
    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    sr = 24000
    t = np.linspace(0, 0.4, int(sr * 0.4), dtype=np.float32)
    wave = 0.2 * np.sin(2 * np.pi * 220 * t)
    for i in range(4):
        sf.write(wav_dir / f"s{i}.wav", wave, sr)

    meta = tmp_path / "metadata.csv"
    meta.write_text(
        "s0.wav|ngochuyen|Xin chào, hello world.\n"
        "s1.wav|ngochuyen|Đây là bài test Python.\n"
        "s2.wav|ngochuyen|ViFastTts hỗ trợ song ngữ.\n"
        "s3.wav|ngochuyen|Good morning Việt Nam!\n",
        encoding="utf-8",
    )
    all_jsonl = tmp_path / "all.jsonl"
    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    build_ipa_manifest(meta, wav_dir, all_jsonl)
    split_ipa_manifest(all_jsonl, train_jsonl, val_jsonl, val_ratio=0.25, seed=7)

    cfg = _tiny_ipa_config()
    cfg["training"]["sample_every_epoch"] = True
    cfg["training"]["sample_text"] = "Xin chào, hello world!"
    run_dir = tmp_path / "run"
    # 3 mẫu train với batch_size=2 => 2 bước / epoch; chạy 3 bước = 2 epoch (lưu 2 file WAV mẫu)
    train_reference(cfg, str(train_jsonl), str(val_jsonl), str(run_dir), max_steps=3)

    sample_wavs = sorted((run_dir / "samples").glob("epoch_*.wav"))
    assert len(sample_wavs) == 2
    assert sample_wavs[0].name.startswith("epoch_0001_")
    assert sample_wavs[1].name.startswith("epoch_0002_")
    audio, audio_sr = sf.read(sample_wavs[0])
    assert audio_sr == 24000 and len(audio) > 0

    ckpt_path = run_dir / "last.pt"
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["arch"] == ARCH_IPA
    assert ckpt["epoch"] == 2
    assert ckpt["vocab_hash"] == IPA_VOCAB_HASH

    onnx_path = tmp_path / "acoustic_ipa.onnx"
    export_onnx(cfg, str(ckpt_path), str(onnx_path), opset_version=18, precision="fp32")
    assert onnx_path.exists()

    ort_model = OnnxAcousticModel(onnx_path, provider="cpu")
    assert ort_model.is_ipa is True
    feats = ort_model.features_from_text("Xin chào, testing English speech!")
    assert feats.ndim == 3 and feats.shape[0] == 1 and feats.shape[2] == 3
    ort_out = ort_model.run(feats, speed=1.0)

    torch_model = build_model(cfg, IpaVocabs.default().sizes(), arch=ARCH_IPA)
    torch_model.load_state_dict(ckpt["model"])
    torch_model.eval()
    with torch.no_grad():
        pt_out = torch_model(
            torch.from_numpy(feats),
            speed=torch.tensor([1.0], dtype=torch.float32),
        )
    max_diff = float(np.max(np.abs(ort_out["mel"] - pt_out["mel"].numpy())))
    assert max_diff < 1e-4, f"ONNX vs PyTorch lệch {max_diff}"


def test_bilingual_config_and_kaggle_notebook_valid() -> None:
    """Config YAML song ngữ hợp lệ và notebook Kaggle là JSON nbformat 4 hợp lệ."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs" / "small_bilingual_ipa.yaml")
    assert cfg["model"]["arch"] == ARCH_IPA
    assert cfg["model"]["hidden_size"] == 192

    nb_path = repo_root / "notebooks" / "kaggle_train_bilingual_ipa.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
