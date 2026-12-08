"""Frontend song ngữ Anh–Việt dùng `sea-g2p` (Apache-2.0) cho kiến trúc `ipa_phoneme`.

Chuyển văn bản hỗn hợp Việt–Anh (hỗ trợ thẻ `<en>...</en>`, `<math>...</math>` và
`custom_reading.json`) thành chuỗi token IPA nguyên tử + 3 ID `[phoneme, prosody, boundary]`.
Giữ nguyên 100% frontend 5 thành phần tiếng Việt (`vocab.py`/`pipeline.py`).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from vifasttts.frontend.custom_reading import apply_custom_reading

#: Phiên bản vocab IPA (tăng khi đổi danh sách hoặc thứ tự ký hiệu).
IPA_VOCAB_VERSION = "sea-ipa-v1"

#: Ký hiệu IPA ghép (ưu tiên khớp dài nhất để không tách rời dấu phụ/âm tắc xát).
_MULTI_CHAR_PHONEMES: tuple[str, ...] = (
    "t̪", "tʰ", "kʰ", "pʰ", "tʃ", "dʒ", "tɕ", "dʑ",
    "aː", "ɑː", "ɔː", "eː", "ɛː", "ɜː", "əː", "iː", "oː", "uː", "ɯː", "yː",
)

#: Danh sách nguyên âm/phụ âm IPA chuẩn cho song ngữ Việt–Anh (nguồn canonical cho hash).
_PHONEME_LIST: list[str] = [
    "<PAD>", "<UNK>", "<SIL>",
    # Ký hiệu ghép (dấu răng, bật hơi, tắc xát, nguyên âm dài)
    *_MULTI_CHAR_PHONEMES,
    # Phụ âm đơn (chia sẻ chung giữa tiếng Việt và tiếng Anh)
    "p", "b", "m", "f", "v", "t", "d", "ɗ", "n", "l", "r", "ɹ", "ɾ",
    "s", "z", "ʃ", "ʒ", "θ", "ð", "c", "j", "k", "g", "ɡ", "x", "ɣ",
    "h", "ŋ", "ɲ", "w", "ʔ", "ʂ", "ʈ", "ʐ", "ɕ", "ʑ", "ʋ", "ç",
    # Nguyên âm đơn (Việt + Anh)
    "a", "ă", "æ", "ɑ", "ɐ", "e", "ɛ", "ə", "ɚ", "ɜ", "ɝ",
    "i", "ɪ", "ᵻ", "o", "ɔ", "u", "ʊ", "ʌ", "ɯ", "ɤ", "y", "ɒ",
]

#: Trọng âm (Anh) và chữ số thanh (Việt) do `sea-g2p` sinh ra.
_PROSODY_LIST: list[str] = [
    "NONE",
    "STRESS_1",  # ˈ
    "STRESS_2",  # ˌ
    "TONE_1", "TONE_2", "TONE_3", "TONE_4", "TONE_5", "TONE_6", "TONE_7",
]

#: Ranh giới từ/âm tiết và dấu câu gắn vào cuối token đứng trước.
_BOUNDARY_LIST: list[str] = [
    "NONE", "WORD", "COMMA", "PERIOD", "QUESTION", "EXCLAMATION", "OTHER",
]

_STRESS_MAP = {"ˈ": "STRESS_1", "ˌ": "STRESS_2"}
_TONE_MAP = {str(d): f"TONE_{d}" for d in (1, 2, 3, 4, 5, 6, 7)}
_PUNCT_RE = re.compile(r"^[.,!?;:\-–—()\"'…]+$")
_SPLIT_CHUNK_RE = re.compile(r"\s+")


def _map(values: list[str]) -> dict[str, int]:
    """Tạo ánh xạ `{ký hiệu: id}` theo đúng thứ tự danh sách."""
    return {value: idx for idx, value in enumerate(values)}


@dataclass(frozen=True)
class IpaToken:
    """Một đơn vị âm vị IPA kèm thông tin trọng âm/thanh và ranh giới."""

    phoneme: str
    prosody: str = "NONE"
    boundary: str = "NONE"

    def to_dict(self) -> dict[str, str]:
        """Chuyển sang dict gọn để lưu vào manifest JSONL."""
        return {"p": self.phoneme, "pr": self.prosody, "b": self.boundary}

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> IpaToken:
        """Khôi phục `IpaToken` từ dict trong manifest."""
        return cls(
            phoneme=str(data["p"]),
            prosody=str(data.get("pr", "NONE")),
            boundary=str(data.get("b", "NONE")),
        )


@dataclass(frozen=True)
class IpaVocabs:
    """Bộ 3 vocab cho kiến trúc `ipa_phoneme`: `[phoneme, prosody, boundary]`."""

    phoneme: dict[str, int]
    prosody: dict[str, int]
    boundary: dict[str, int]

    @classmethod
    def default(cls) -> IpaVocabs:
        """Bộ vocab IPA chuẩn song ngữ Anh–Việt (nguồn canonical cho `IPA_VOCAB_HASH`)."""
        return cls(
            phoneme=_map(_PHONEME_LIST),
            prosody=_map(_PROSODY_LIST),
            boundary=_map(_BOUNDARY_LIST),
        )

    def sizes(self) -> list[int]:
        """Trả danh sách kích thước 3 bảng embedding `[n_phoneme, n_prosody, n_boundary]`."""
        return [len(self.phoneme), len(self.prosody), len(self.boundary)]

    def encode_token(self, token: IpaToken) -> list[int]:
        """Mã hoá 1 `IpaToken` → `[phoneme_id, prosody_id, boundary_id]`."""
        unk = self.phoneme["<UNK>"]
        return [
            self.phoneme.get(token.phoneme, unk),
            self.prosody.get(token.prosody, 0),
            self.boundary.get(token.boundary, 0),
        ]

    def encode(self, tokens: list[IpaToken]) -> list[list[int]]:
        """Mã hoá danh sách `IpaToken` → list `[L, 3]` ID nguyên."""
        return [self.encode_token(token) for token in tokens]


def ipa_vocab_payload() -> dict[str, list[str]]:
    """Trả 3 danh sách token theo đúng thứ tự ID (nguồn canonical cho hash)."""
    vocabs = IpaVocabs.default()
    return {
        "phoneme": list(vocabs.phoneme),
        "prosody": list(vocabs.prosody),
        "boundary": list(vocabs.boundary),
    }


def ipa_vocab_hash() -> str:
    """SHA256 của vocab IPA canonical; đổi ký hiệu hoặc thứ tự là đổi hash."""
    canonical = json.dumps(ipa_vocab_payload(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


#: Hash của vocab IPA hiện hành; ghi vào checkpoint/ONNX và kiểm tra khi nạp.
IPA_VOCAB_HASH = ipa_vocab_hash()


def verify_ipa_vocab_hash(state: dict, source: str) -> None:
    """Kiểm tra `vocab_hash` cho artifact `ipa_phoneme`."""
    value = state.get("vocab_hash") if isinstance(state, dict) else None
    if value is None:
        return
    if str(value) != IPA_VOCAB_HASH:
        raise ValueError(
            f"{source}: ipa vocab_hash không khớp (artifact {value!s} vs frontend {IPA_VOCAB_HASH}). "
            f"vocab_version hiện tại: {IPA_VOCAB_VERSION}."
        )


@lru_cache(maxsize=4)
def _get_sea_pipeline(lang: str = "vi"):
    """Khởi tạo và cache `SEAPipeline` (tránh nạp lại từ điển nhị phân 28 MB mỗi câu)."""
    try:
        from sea_g2p import SEAPipeline
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        raise RuntimeError(
            "Thiếu thư viện `sea-g2p`. Cài bằng: pip install sea-g2p (hoặc pip install -e '.[bilingual]')."
        ) from exc
    return SEAPipeline(lang=lang)


def phonemize_ipa(text: str, *, lang: str = "vi", use_custom_reading: bool = True) -> str:
    """Chuyển văn bản Anh–Việt sang chuỗi IPA bằng `sea-g2p`.

    Áp dụng `custom_reading.json` trước khi đưa vào `sea-g2p` để giữ quy tắc đọc riêng.
    """
    cleaned = apply_custom_reading(text) if use_custom_reading else text
    cleaned = cleaned.strip()
    if not cleaned:
        return ""
    pipeline = _get_sea_pipeline(lang)
    return str(pipeline.run(cleaned)).strip()


def _boundary_from_punct(punct: str) -> str:
    """Ánh xạ cụm dấu câu sang nhãn ranh giới chuẩn."""
    if "?" in punct:
        return "QUESTION"
    if "!" in punct:
        return "EXCLAMATION"
    if "." in punct or "…" in punct:
        return "PERIOD"
    if any(ch in punct for ch in (",", ";", ":")):
        return "COMMA"
    return "OTHER" if punct else "WORD"


def tokenize_ipa_string(ipa: str) -> list[IpaToken]:
    """Tách chuỗi IPA của `sea-g2p` thành danh sách `IpaToken` tất định.

    - Khớp ký hiệu ghép ưu tiên dài nhất (`t̪`, `tʃ`, `dʒ`, nguyên âm dài `aː`...).
    - Gắn dấu trọng âm (`ˈ`, `ˌ`) vào âm vị kế tiếp; gắn số thanh (`1`..`7`) vào âm vị
      ngay trước đó (hoặc giữ prosody nếu chưa có thanh).
    - Gắn ranh giới từ/dấu câu vào âm vị cuối của từng cụm cách nhau bằng khoảng trắng.
    """
    ipa = ipa.strip()
    if not ipa:
        return []
    tokens: list[IpaToken] = []
    chunks = _SPLIT_CHUNK_RE.split(ipa)
    for chunk in chunks:
        if not chunk:
            continue
        # Tách dấu câu cuối cụm (vd: "wˈɜːld!" → body="wˈɜːld", punct="!")
        punct = ""
        body = chunk
        while body and _PUNCT_RE.match(body[-1]):
            punct = body[-1] + punct
            body = body[:-1]
        # Bỏ dấu câu đứng đầu (vd ngoặc mở)
        while body and _PUNCT_RE.match(body[0]):
            body = body[1:]
        if not body:
            if punct and tokens:
                last = tokens[-1]
                tokens[-1] = IpaToken(last.phoneme, last.prosody, _boundary_from_punct(punct))
            continue

        chunk_tokens: list[IpaToken] = []
        pending_prosody = "NONE"
        idx = 0
        length = len(body)
        while idx < length:
            ch = body[idx]
            if ch == "-":
                # sea-g2p dùng '-' làm dấu nối nội âm tiết (vd "nhanh" → "ɲˈe-ɲ")
                idx += 1
                continue
            if ch in _STRESS_MAP:
                pending_prosody = _STRESS_MAP[ch]
                idx += 1
                continue
            if ch in _TONE_MAP:
                tone_label = _TONE_MAP[ch]
                if chunk_tokens:
                    prev = chunk_tokens[-1]
                    chunk_tokens[-1] = IpaToken(prev.phoneme, tone_label, prev.boundary)
                else:
                    pending_prosody = tone_label
                idx += 1
                continue
            # Khớp ký hiệu ghép 2 ký tự trước
            matched = None
            if idx + 2 <= length and body[idx:idx + 2] in _MULTI_CHAR_PHONEMES:
                matched = body[idx:idx + 2]
                idx += 2
            else:
                matched = ch
                idx += 1
            chunk_tokens.append(IpaToken(phoneme=matched, prosody=pending_prosody, boundary="NONE"))
            pending_prosody = "NONE"

        if chunk_tokens:
            boundary = _boundary_from_punct(punct) if punct else "WORD"
            last = chunk_tokens[-1]
            chunk_tokens[-1] = IpaToken(last.phoneme, last.prosody, boundary)
            tokens.extend(chunk_tokens)
    return tokens


def encode_text_ipa(
    text: str,
    *,
    lang: str = "vi",
    use_custom_reading: bool = True,
) -> tuple[str, list[IpaToken], list[list[int]]]:
    """Đường ống đầy đủ: `text` → `(ipa_str, tokens, ids [L, 3])`."""
    ipa = phonemize_ipa(text, lang=lang, use_custom_reading=use_custom_reading)
    tokens = tokenize_ipa_string(ipa)
    vocabs = IpaVocabs.default()
    return ipa, tokens, vocabs.encode(tokens)
