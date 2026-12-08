"""Model acoustic cấp âm vị IPA (`arch="ipa_phoneme"`) cho song ngữ Anh–Việt.

Nhận chuỗi token IPA 3 kênh `[B, L, 3]` (`phoneme, prosody, boundary`) từ `sea_g2p_frontend`.
Tái sử dụng thân `ConformerLite` encoder/decoder, `LengthRegulator`, `ConvPredictor`,
`mel` head 100 bin và `postnet` của ViFastTts để:
- warm-start được phần thân từ checkpoint tiếng Việt (`v1_syl` / `v2_slot5`) khi dữ liệu nhỏ;
- xuất ONNX động (opset 18, `dynamo=False`) kèm đầu vào `speed` float32 `[1]`.
"""

from __future__ import annotations

import torch
from torch import nn

from vifasttts.models.components import ComponentEmbedding, ConvPredictor
from vifasttts.models.conformer import ConformerLite
from vifasttts.models.vifasttts import LengthRegulator, ViFastTtsModel

ARCH_IPA = "ipa_phoneme"


class ViFastTtsIpaModel(nn.Module):
    """Acoustic model song ngữ cấp âm vị IPA (`arch="ipa_phoneme"`).

    Input: `features [B, L, 3]` int64 (`phoneme, prosody, boundary`).
    Output: `mel`, `log_duration`, `durations`, `f0`, `vuv_logits`, `energy`,
    (tuỳ chọn `phonation`), `lengths`, (tuỳ chọn `mel_pre`).
    """

    def __init__(self, config: dict, vocab_sizes: list[int]) -> None:
        """`vocab_sizes`: 3 vocab size `[n_phoneme, n_prosody, n_boundary]`."""
        super().__init__()
        m = config["model"]
        h = int(m["hidden_size"])
        self.arch = ARCH_IPA
        self.hidden_size = h
        self.use_phonation = bool(m.get("use_phonation", False))
        self.embedding = ComponentEmbedding(vocab_sizes, int(m["component_dim"]), h)
        self.encoder = ConformerLite(
            int(m["encoder_layers"]), h, int(m["attention_heads"]),
            int(m["ffn_size"]), int(m["conv_kernel_size"]), float(m["dropout"]),
        )
        self.duration = ConvPredictor(h, 1, int(m["duration_layers"]), float(m["dropout"]))
        self.f0 = ConvPredictor(h, 1, int(m["variance_layers"]), float(m["dropout"]))
        self.vuv = ConvPredictor(h, 1, int(m["variance_layers"]), float(m["dropout"]))
        self.energy = ConvPredictor(h, 1, int(m["variance_layers"]), float(m["dropout"]))
        if self.use_phonation:
            self.phonation = ConvPredictor(h, 3, int(m["variance_layers"]), float(m["dropout"]))
        self.length_regulator = LengthRegulator()
        self.variance_proj = nn.Linear(3 + (3 if self.use_phonation else 0), h)
        self.position_proj = nn.Linear(1, h)
        self.decoder = ConformerLite(
            int(m["decoder_layers"]), h, int(m["attention_heads"]),
            int(m["ffn_size"]), int(m["conv_kernel_size"]), float(m["dropout"]),
        )
        self.mel = nn.Linear(h, int(config["mel"]["n_mels"]))
        self.use_postnet = bool(m.get("use_postnet", False))
        if self.use_postnet:
            mel_dim = int(config["mel"]["n_mels"])
            self.postnet = nn.Sequential(
                nn.Conv1d(mel_dim, 256, 5, padding=2), nn.LeakyReLU(0.1),
                nn.Conv1d(256, 256, 5, padding=2), nn.LeakyReLU(0.1),
                nn.Conv1d(256, 256, 5, padding=2), nn.LeakyReLU(0.1),
                nn.Conv1d(256, 256, 5, padding=2), nn.LeakyReLU(0.1),
                nn.Conv1d(256, mel_dim, 5, padding=2),
            )

    def forward(
        self,
        features: torch.Tensor,
        durations: torch.Tensor | None = None,
        input_lengths: torch.Tensor | None = None,
        speed: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """`features [B, L, 3]` → dict đầu ra cấp frame/phoneme."""
        padding_mask = None
        if input_lengths is not None:
            steps = torch.arange(features.size(1), device=features.device)
            padding_mask = steps.view(1, -1) < input_lengths.unsqueeze(1)
        x = self.encoder(self.embedding(features), padding_mask)
        log_d = self.duration(x).squeeze(-1)
        ph_f0 = self.f0(x).squeeze(-1)
        ph_vuv = self.vuv(x).squeeze(-1)
        ph_energy = self.energy(x).squeeze(-1)
        if durations is None:
            raw_d = (torch.exp(log_d) - 1.0).clamp_min(1.0)
            if speed is not None:
                raw_d = (raw_d / speed.clamp_min(0.25)).clamp_min(1.0)
            durations = torch.round(raw_d).long()
        expanded, lengths, frame_mask = self.length_regulator(x, durations)
        exp_f0, _, _ = self.length_regulator(ph_f0.unsqueeze(-1), durations)
        exp_vuv, _, _ = self.length_regulator(ph_vuv.unsqueeze(-1), durations)
        exp_energy, _, _ = self.length_regulator(ph_energy.unsqueeze(-1), durations)
        variance_terms = [exp_f0, torch.sigmoid(exp_vuv), exp_energy]
        ph_phonation = None
        if self.use_phonation:
            ph_phonation = self.phonation(x)
            exp_phonation, _, _ = self.length_regulator(ph_phonation, durations)
            variance_terms.append(exp_phonation)
        variance = torch.cat(variance_terms, dim=-1)
        positions = ViFastTtsModel._frame_positions(durations, expanded.size(1)).unsqueeze(-1)
        dec_in = expanded + self.variance_proj(variance) + self.position_proj(positions)
        dec_out = self.decoder(dec_in, frame_mask)
        mel_pre = self.mel(dec_out)
        mel = mel_pre
        if self.use_postnet:
            # Postnet residual trên trục thời gian [B, n_mels, T]
            mel = mel_pre + self.postnet(mel_pre.transpose(1, 2)).transpose(1, 2)
        mel = mel * frame_mask.unsqueeze(-1)
        result: dict[str, torch.Tensor] = {
            "mel": mel,
            "log_duration": log_d,
            "durations": durations,
            "f0": ph_f0,
            "vuv_logits": ph_vuv,
            "energy": ph_energy,
        }
        if ph_phonation is not None:
            result["phonation"] = ph_phonation
        result["lengths"] = lengths
        if self.use_postnet:
            result["mel_pre"] = mel_pre * frame_mask.unsqueeze(-1)
        return result
