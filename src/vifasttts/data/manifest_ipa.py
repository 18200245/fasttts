"""Manifest IPA cho dataset song ngữ Anh–Việt dùng `sea-g2p`.

Hỗ trợ trực tiếp định dạng CSV 3 cột (`file.wav|speaker|<text>`) lẫn 2 cột (`id|<text>`),
chia train/val tất định, xuất từ điển phát âm MFA từ `sea-g2p`, và đọc duration từ TextGrid.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from vifasttts.frontend.sea_g2p_frontend import (
    IPA_VOCAB_HASH,
    IPA_VOCAB_VERSION,
    IpaVocabs,
    encode_text_ipa,
    phonemize_ipa,
    tokenize_ipa_string,
)

_HEADER_FIRST = frozenset({"file", "filename", "audio", "audio_path", "id", "path", "wav"})
_HEADER_LAST = frozenset({"text", "transcript", "sentence", "utterance"})
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def _resolve_audio_path(wav_dir: Path, audio_ref: str) -> tuple[str, Path]:
    """Chuẩn hoá `audio_ref` (có hoặc không có `.wav` / đường dẫn con) → `(sample_id, path)`."""
    ref = audio_ref.strip()
    ref_path = Path(ref)
    if ref_path.suffix.lower() == ".wav":
        sample_id = ref_path.stem
        candidate = wav_dir / ref_path
        if not candidate.exists():
            alt = wav_dir / ref_path.name
            if alt.exists():
                candidate = alt
        return sample_id, candidate
    return ref_path.stem, wav_dir / f"{ref}.wav"


def build_ipa_manifest(
    metadata: str | Path,
    wav_dir: str | Path,
    output: str | Path,
    *,
    lang: str = "vi",
    use_custom_reading: bool = True,
    skip_missing_audio: bool = False,
) -> dict[str, Any]:
    """CSV `file.wav|speaker|<text>` (hoặc `id|<text>`) + thư mục WAV → manifest IPA JSONL.

    Trả về thống kê ngắn (`written`, `skipped_empty`, `skipped_missing`, `unk_tokens`, `total_tokens`).
    """
    wav_root = Path(wav_dir)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vocabs = IpaVocabs.default()
    unk_id = vocabs.phoneme["<UNK>"]

    rows: list[dict[str, Any]] = []
    skipped_empty = 0
    skipped_missing = 0
    unk_tokens = 0
    total_tokens = 0

    with Path(metadata).open("r", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle, delimiter="|")
        for idx, row in enumerate(reader):
            if not row or len(row) < 2:
                continue
            if idx == 0 and row[0].strip().lower() in _HEADER_FIRST and row[-1].strip().lower() in _HEADER_LAST:
                continue
            audio_ref = row[0].strip()
            if len(row) >= 3:
                speaker = row[1].strip()
                text = "|".join(row[2:]).strip()
            else:
                speaker = ""
                text = row[1].strip()
            if not audio_ref or not text:
                skipped_empty += 1
                continue
            sample_id, wav_path = _resolve_audio_path(wav_root, audio_ref)
            if skip_missing_audio and not wav_path.exists():
                skipped_missing += 1
                continue
            ipa_str, tokens, ids = encode_text_ipa(
                text, lang=lang, use_custom_reading=use_custom_reading
            )
            if not tokens:
                skipped_empty += 1
                continue
            total_tokens += len(ids)
            unk_tokens += sum(1 for triple in ids if triple[0] == unk_id)
            rows.append({
                "id": sample_id,
                "speaker": speaker,
                "audio_path": str(wav_path),
                "text": text,
                "ipa": ipa_str,
                "ipa_tokens": [tok.to_dict() for tok in tokens],
                "vocab_version": IPA_VOCAB_VERSION,
                "vocab_hash": IPA_VOCAB_HASH,
            })

    with out_path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(entry, ensure_ascii=False) + "\n" for entry in rows)

    return {
        "written": len(rows),
        "skipped_empty": skipped_empty,
        "skipped_missing": skipped_missing,
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
    }


def split_ipa_manifest(
    manifest: str | Path,
    train_output: str | Path,
    val_output: str | Path,
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
    min_val: int = 1,
) -> dict[str, int]:
    """Chia manifest IPA thành train/val tất định theo seed."""
    with Path(manifest).open("r", encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    if len(lines) < 2:
        raise ValueError("Manifest cần tối thiểu 2 dòng để chia train/val")
    rng = random.Random(seed)
    indices = list(range(len(lines)))
    rng.shuffle(indices)
    val_count = max(min_val, int(round(len(lines) * val_ratio)))
    val_count = min(val_count, len(lines) - 1)
    val_set = set(indices[:val_count])
    train_lines = [line for i, line in enumerate(lines) if i not in val_set]
    val_lines = [line for i, line in enumerate(lines) if i in val_set]

    for target, subset in ((Path(train_output), train_lines), (Path(val_output), val_lines)):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(subset), encoding="utf-8")
    return {"train": len(train_lines), "val": len(val_lines)}


def export_mfa_dictionary(
    manifest: str | Path,
    output_dict: str | Path,
    *,
    lang: str = "vi",
) -> dict[str, int]:
    """Sinh từ điển phát âm MFA (`word\\tp1 p2 ...`) cho mọi từ Anh–Việt trong manifest bằng `sea-g2p`."""
    words: set[str] = set()
    with Path(manifest).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for match in _WORD_RE.findall(str(row.get("text", ""))):
                words.add(match.lower())

    entries: list[str] = []
    for word in sorted(words):
        ipa = phonemize_ipa(word, lang=lang, use_custom_reading=False)
        phones = [tok.phoneme for tok in tokenize_ipa_string(ipa)]
        if phones:
            entries.append(f"{word}\t{' '.join(phones)}\n")

    out_path = Path(output_dict)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(entries), encoding="utf-8")
    return {"unique_words": len(words), "written_entries": len(entries)}


def ipa_coverage_report(manifest: str | Path) -> dict[str, Any]:
    """Thống kê phân bố âm vị IPA và tỷ lệ `<UNK>` trước khi train."""
    vocabs = IpaVocabs.default()
    phonemes: Counter[str] = Counter()
    prosodies: Counter[str] = Counter()
    total_rows = 0
    total_tokens = 0
    unk_tokens = 0
    with Path(manifest).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total_rows += 1
            row = json.loads(line)
            for tok in row.get("ipa_tokens", []):
                p = str(tok.get("p", ""))
                pr = str(tok.get("pr", "NONE"))
                phonemes[p] += 1
                prosodies[pr] += 1
                total_tokens += 1
                if p not in vocabs.phoneme:
                    unk_tokens += 1
    return {
        "rows": total_rows,
        "tokens": total_tokens,
        "unique_phonemes": len(phonemes),
        "unk_tokens": unk_tokens,
        "top_phonemes": phonemes.most_common(20),
        "prosody": dict(prosodies),
    }
