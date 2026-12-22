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

# Kata pengisi umum yang tidak membedakan diagnosis (kata negasi seperti "tidak"/"tanpa" tetap dipertahankan)
CLINICAL_STOPWORDS: list[str] = [
    "pasien",
    "datang",
    "dengan",
    "keluhan",
    "utama",
    "riwayat",
    "penyakit",
    "dahulu",
    "sekarang",
    "sejak",
    "lalu",
    "yang",
    "dan",
    "di",
    "ke",
    "dari",
    "pada",
    "untuk",
    "ini",
    "itu",
    "tersebut",
    "juga",
    "serta",
    "atau",
    "oleh",
    "sudah",
    "masih",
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
    doc_parts = [part for part in (ku, rpd, rps) if part != "tidak ada data"]
    doc = ". ".join(doc_parts)
    return doc, {"keluhan_utama": ku, "rpd": rpd, "rps": rps}


def parse_diagnosa_raw(raw: str | None) -> tuple[str, list[str]]:
    if not raw:
        return "", []
    tokens = [part.strip().upper() for part in str(raw).split("#") if part.strip()]
    if not tokens:
        return "", []
    return tokens[0], tokens[1:]