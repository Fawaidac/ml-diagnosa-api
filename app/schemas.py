from pydantic import BaseModel, Field


class DiagnoseRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=100)
    keluhan_utama: str = Field(default="", max_length=2000)
    riwayat_penyakit_dahulu: str = Field(default="", max_length=2000)
    riwayat_penyakit_sekarang: str = Field(default="", max_length=4000)


class PrimaryDiagnosis(BaseModel):
    kode: str
    sumber: str


class ReferenceCase(BaseModel):
    kunjungan_id: int | str
    diagnosa_raw: str
    diagnosa_primer: str
    diagnosa_sekunder: list[str]
    procedure_raw: str = ""
    procedure_tindakan: list[str] = Field(default_factory=list)
    total_klaim: int | None = None
    jnsrawat: str = ""
    similarity: float


class DiagnoseResponse(BaseModel):
    session_id: str | None = None
    source: str  # "svm" | "llm"
    is_uncertain: bool
    confidence: float
    margin: float
    latency_ms: int
    diagnosa_primer: PrimaryDiagnosis
    kandidat_sekunder: list[str]
    kandidat_prosedur: list[str] = Field(default_factory=list)
    referensi_kasus: list[ReferenceCase]
    catatan_klinis: str | None = None
    narasi: str
    disclaimer: str = (
        "Rekomendasi pendukung keputusan klinis (CDSS); "
        "validasi akhir tetap pada DPJP/coder."
    )