import re
from typing import Any

EMPTY_TOKENS = {
    "",
    "-",
    "--",
    "tidak diketahui",
    "tidak ada",
    "tidak ada data",
    "none",
    "null",
    "nan",
    "n/a",
    "nihil",
}

KAMUS_MEDIS: list[tuple[str, str]] = [
    (r"\bpx\b", "pasien"),
    (r"\bos\b", "pasien"),
    (r"\bht\b", "hipertensi"),
    (r"\bdm\b", "diabetes melitus"),
    (r"\btd\b", "tekanan darah"),
    (r"\byll\b", "yang lalu"),
    (r"\bsjk\b", "sejak"),
    (r"\bdgn\b", "dengan"),
    (r"\bpost\b", "setelah"),
    (r"\bsmrs\b", "sebelum masuk rumah sakit"),
    (r"\bbab\b", "buang air besar"),
    (r"\bbak\b", "buang air kecil"),
    (r"\btbc\b", "tuberkulosis"),
    (r"\bisk\b", "infeksi saluran kemih"),
    (r"\bckd\b", "gagal ginjal kronis"),
    (r"\bggk\b", "gagal ginjal kronis"),
    (r"\bchf\b", "gagal jantung"),
    (r"\bppok\b", "penyakit paru obstruktif kronis"),
    (r"\bkll\b", "kecelakaan lalu lintas"),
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
    doc_parts = [
        f"{tag} {val}"
        for tag, val in (("ku", ku), ("rpd", rpd), ("rps", rps))
        if val != "tidak ada data"
    ]
    doc = ". ".join(doc_parts)
    return doc, {"keluhan_utama": ku, "rpd": rpd, "rps": rps}


def split_hash_codes(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip().upper() for part in str(raw).split("#") if part.strip()]


def parse_diagnosa_raw(raw: str | None) -> tuple[str, list[str]]:
    tokens = split_hash_codes(raw)
    if not tokens:
        return "", []
    return tokens[0], tokens[1:]


def parse_procedure_raw(raw: str | None) -> list[str]:
    seen: set[str] = set()
    unique_codes: list[str] = []
    for token in split_hash_codes(raw):
        code = re.sub(r"\+\d+$", "", token)
        if code and code not in seen:
            seen.add(code)
            unique_codes.append(code)
    return unique_codes


def normalize_jnsrawat(value: Any) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value).strip())
    if not cleaned:
        return ""
    key = cleaned.lower().replace(".", "").replace(" ", "")
    if key in {"rinap", "rawatinap", "ranap", "inap", "ri"}:
        return "R.Inap"
    if key in {"rjalan", "rawatjalan", "rajal", "jalan", "rj"}:
        return "R.Jalan"
    return cleaned