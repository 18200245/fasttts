"""Dataset và collate cho model song ngữ `arch="ipa_phoneme"`.

Đọc manifest IPA (`ipa_tokens`), tái sử dụng `FeatureCache` + `extract_features` hiện có
của ViFastTts để giữ nguyên hợp đồng mel 100 bin @ 24 kHz (tương thích Vocos pretrained).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from vifasttts.data.cache import FeatureCache
from vifasttts.data.dataset import ManifestDataset, allocate_durations
from vifasttts.data.features import extract_features
from vifasttts.frontend.sea_g2p_frontend import IpaToken, IpaVocabs


class IpaDataset(Dataset):
    """Dataset huấn luyện acoustic song ngữ cấp âm vị IPA (`[L, 3]`)."""

    def __init__(
        self,
        manifest: str | Path,
        config: dict[str, Any],
        cache_dir: str | Path | None = None,
        *,
        min_tokens: int = 2,
    ) -> None:
        """Nạp manifest IPA + config feature; `min_tokens=2` tránh lỗi conv backward độ dài 1."""
        self.rows = [
            row for row in ManifestDataset(manifest).rows
            if len(row.get("ipa_tokens") or []) >= min_tokens
        ]
        self.config = config
        self.vocabs = IpaVocabs.default()
        self.cache = FeatureCache(cache_dir, config) if cache_dir is not None else None

    def __len__(self) -> int:
        """Số mẫu hợp lệ trong manifest."""
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Trả tensor cấp âm vị (`features [L,3]`, `durations`, `spans`, `f0`, `vuv`, `energy`) + `mel [T,M]`."""
        row = self.rows[index]
        tokens = [IpaToken.from_dict(item) for item in row["ipa_tokens"]]
        features = torch.tensor(self.vocabs.encode(tokens), dtype=torch.long)
        token_count = features.size(0)

        if self.cache is not None:
            extracted = self.cache.get(row)
            if extracted is None:
                extracted = extract_features(row["audio_path"], self.config)
                self.cache.put(row, extracted)
        else:
            extracted = extract_features(row["audio_path"], self.config)

        mel = extracted["mel"]
        frames = mel.size(0)
        durations_list = row.get("durations")
        gaps_list = row.get("gaps")
        forced = False
        if durations_list and len(durations_list) == token_count:
            durations = torch.tensor(durations_list, dtype=torch.long)
            spans = durations.clone()
            if gaps_list is not None and len(gaps_list) == token_count:
                spans = durations + torch.tensor(gaps_list, dtype=torch.long)
            if int(spans.sum()) == frames:
                forced = True
        if not forced:
            durations = torch.tensor(allocate_durations(frames, token_count), dtype=torch.long)
            spans = durations.clone()

        f0 = torch.zeros(token_count)
        vuv = torch.zeros(token_count)
        energy = torch.zeros(token_count)
        frame_phonation = None
        if "hnr" in extracted:
            channels = [name for name in ("hnr", "tilt", "glottalization") if name in extracted]
            if "tilt" not in extracted and "jitter" in extracted:
                channels = ["hnr", "jitter", "glottalization"]
            if len(channels) == 3:
                frame_phonation = torch.stack([extracted[name] for name in channels], dim=-1)
        phonation = torch.zeros(token_count, 3)

        start = 0
        frame_f0 = extracted["f0"]
        frame_vuv = extracted["vuv"]
        frame_energy = extracted["energy"]
        for i, duration in enumerate(durations.tolist()):
            end = min(frames, start + duration)
            if end > start:
                f0[i] = frame_f0[start:end].mean()
                vuv[i] = (frame_vuv[start:end].mean() > 0.5).float()
                energy[i] = frame_energy[start:end].mean()
                if frame_phonation is not None:
                    phonation[i] = frame_phonation[start:end].mean(dim=0)
            start += int(spans[i].item())

        item: dict[str, torch.Tensor] = {
            "features": features,
            "durations": durations,
            "spans": spans,
            "f0": f0,
            "vuv": vuv,
            "energy": energy,
            "mel": mel,
        }
        if frame_phonation is not None:
            item["phonation"] = phonation
        return item


def collate_ipa_batch(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pad batch IPA: `features [B, Lmax, 3]`, `mel [B, Tmax, M]` và length masks."""
    batch = len(items)
    token_max = max(item["features"].size(0) for item in items)
    frame_max = max(item["mel"].size(0) for item in items)
    feat_dim = items[0]["features"].size(1)
    mel_dim = items[0]["mel"].size(1)
    has_phonation = "phonation" in items[0]

    features = torch.zeros(batch, token_max, feat_dim, dtype=torch.long)
    durations = torch.zeros(batch, token_max, dtype=torch.long)
    spans = torch.zeros(batch, token_max, dtype=torch.long)
    f0 = torch.zeros(batch, token_max)
    vuv = torch.zeros(batch, token_max)
    energy = torch.zeros(batch, token_max)
    phonation = torch.zeros(batch, token_max, 3)
    mel = torch.zeros(batch, frame_max, mel_dim)
    syllable_lengths = torch.zeros(batch, dtype=torch.long)
    mel_lengths = torch.zeros(batch, dtype=torch.long)

    for i, item in enumerate(items):
        n, t = item["features"].size(0), item["mel"].size(0)
        features[i, :n] = item["features"]
        durations[i, :n] = item["durations"]
        spans[i, :n] = item.get("spans", item["durations"])
        f0[i, :n] = item["f0"]
        vuv[i, :n] = item["vuv"]
        energy[i, :n] = item["energy"]
        if has_phonation:
            phonation[i, :n] = item["phonation"]
        mel[i, :t] = item["mel"]
        syllable_lengths[i] = n
        mel_lengths[i] = t

    output: dict[str, torch.Tensor] = {
        "features": features,
        "durations": durations,
        "spans": spans,
        "f0": f0,
        "vuv": vuv,
        "energy": energy,
        "mel": mel,
        "syllable_lengths": syllable_lengths,
        "mel_lengths": mel_lengths,
    }
    if has_phonation:
        output["phonation"] = phonation
    return output
