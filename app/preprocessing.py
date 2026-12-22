import re
from typing import Any

EMPTY_TOKENS = {"", "-", "tidak diketahui", "tidak ada", "none", "null", "nan"}

KAMUS_MEDIS: list[tuple[str, str]] = [
    (r"\bpx\b", "pasien"),
    (r"\bht\b", "hipertensi"),
    (r"\bdm\b", "diabetes melitus"),
    (r"\byll\b", "yang lalu"),
    (r"\btd\b", "tadi"),
    (r"\bsjk\b", "sejak"),
    (r"\bdgn\b", "dengan"),
    (r"\bpost\b", "setelah"),
    (r"\bku\b", "keluhan utama"),
    (r"\brpd\b", "riwayat penyakit dahulu"),
    (r"\brps\b", "riwayat penyakit sekarang"),
]


def normalize_field(value: Any) -> str:
    if value is None:
        return "tidak ada data"
    text = re.sub(r"\s+", " ", str(value).strip().lower())
    if text in EMPTY_TOKENS:
        return "tidak ada data"
    for pattern, replacement in KAMUS_MEDIS:
        text = re.sub(pattern, replacement, text)
    return text.strip()


def build_anamnesa_doc(
    keluhan_utama: str | None,
    riwayat_penyakit_dahulu: str | None,
    riwayat_penyakit_sekarang: str | None,
) -> tuple[str, dict[str, str]]:
    ku = normalize_field(keluhan_utama)
    rpd = normalize_field(riwayat_penyakit_dahulu)
    rps = normalize_field(riwayat_penyakit_sekarang)
    doc = (
        f"Keluhan Utama: {ku}. "
        f"Riwayat Penyakit Dahulu: {rpd}. "
        f"Riwayat Penyakit Sekarang: {rps}."
    )
    return doc, {"keluhan_utama": ku, "rpd": rpd, "rps": rps}


def parse_diagnosa_raw(raw: str | None) -> tuple[str, list[str]]:
    if not raw:
        return "", []
    tokens = [part.strip() for part in str(raw).split("#") if part.strip()]
    if not tokens:
        return "", []
    return tokens[0], tokens[1:]