from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.llm_router import LLMFallbackRouter
from app.preprocessing import build_anamnesa_doc
from app.schemas import DiagnoseResponse, PrimaryDiagnosis, ReferenceCase


class DiagnosisEngine:
    def __init__(self, artifacts_dir: str) -> None:
        base = Path(artifacts_dir)
        self.vectorizer = joblib.load(base / "vectorizer.joblib")
        self.model = joblib.load(base / "svm_model.joblib")
        corpus_bundle = joblib.load(base / "corpus_index.joblib")
        self.corpus_matrix = corpus_bundle["matrix"]
        self.corpus_records: list[dict[str, Any]] = corpus_bundle["records"]
        self.secondary_freq: dict[str, dict[str, int]] = corpus_bundle.get("secondary_freq", {})
        self.llm_router = LLMFallbackRouter()

    def _retrieve_references(self, query_vec: Any, top_k: int) -> list[ReferenceCase]:
        scores = cosine_similarity(query_vec, self.corpus_matrix).ravel()
        top_idx = np.argsort(-scores)[:top_k]
        refs: list[ReferenceCase] = []
        for idx in top_idx:
            rec = self.corpus_records[int(idx)]
            refs.append(
                ReferenceCase(
                    kunjungan_id=rec["kunjungan_id"],
                    diagnosa_raw=rec["diagnosa_raw"],
                    diagnosa_primer=rec["diagnosa_primer"],
                    diagnosa_sekunder=rec["diagnosa_sekunder"],
                    similarity=round(float(scores[int(idx)]), 4),
                )
            )
        return refs

    def _suggest_secondary(self, primary_code: str, refs: list[ReferenceCase]) -> list[str]:
        counter: Counter[str] = Counter()
        for code, freq in self.secondary_freq.get(primary_code, {}).items():
            counter[code] += freq
        for ref in refs:
            for code in ref.diagnosa_sekunder:
                counter[code] += 2
        return [code for code, _ in counter.most_common(3)]

    @staticmethod
    def _summarize_fields(fields: dict[str, str]) -> str:
        parts: list[str] = []
        labels = (
            ("keluhan_utama", "keluhan utama"),
            ("rpd", "riwayat dahulu"),
            ("rps", "riwayat sekarang"),
        )
        for key, label in labels:
            val = fields.get(key, "")
            if val and val != "tidak ada data":
                parts.append(f"{label} ({val})")
        return ", ".join(parts) if parts else "data anamnesa minimal"

    def _build_narrative(
        self,
        fields: dict[str, str],
        primary_code: str,
        confidence: float,
        sekunder: list[str],
        refs: list[ReferenceCase],
        catatan: str | None,
        source: str,
    ) -> str:
        summary = self._summarize_fields(fields)
        bullets: list[str] = []

        if primary_code == "OTHER":
            bullets.append(
                f"- Berdasarkan {summary}, pola kasus ini belum cukup spesifik untuk dikunci ke satu kode ICD-10 tunggal."
            )
        else:
            sumber_label = "analisis AI" if source == "llm" else f"model lokal (keyakinan {confidence:.0%})"
            bullets.append(
                f"- Berdasarkan {summary}, arah diagnosis utama sementara mengarah ke kode {primary_code} ({sumber_label})."
            )

        if sekunder:
            bullets.append(
                f"- Bisa juga mempertimbangkan kode penyerta/alternatif: {', '.join(sekunder)} sesuai temuan klinis dominan."
            )

        if refs:
            seen_codes: list[str] = []
            for r in refs[:3]:
                if r.diagnosa_primer and r.diagnosa_primer not in seen_codes:
                    seen_codes.append(r.diagnosa_primer)
            if seen_codes:
                bullets.append(
                    f"- Dari kasus historis terdekat (kemiripan {refs[0].similarity:.0%}), pola yang sering tercatat: {' / '.join(seen_codes)}."
                )

        if catatan and catatan.startswith("LLM fallback gagal"):
            bullets.append(f"- Catatan sistem: {catatan}")
        elif catatan:
            bullets.append(f"- Catatan klinis: {catatan}")

        bullets.append(
            "- Untuk mengunci kode final yang akurat, lengkapi hasil pemeriksaan fisik, lab/penunjang, dan konfirmasi DPJP."
        )

        return (
            "Halo Kak, menurut Soesie begini kerangka coding awalnya. "
            "Perlu dicatat: keluhan saja belum bisa jadi diagnosis final — Soesie butuh data penunjang untuk kode yang akurat.\n\n"
            "Yang bisa Soesie sampaikan sekarang:\n\n"
            "Kemungkinan arah diagnosis (belum final)\n"
            + "\n".join(bullets)
        )

    async def _llm_fallback(
        self,
        fields: dict[str, str],
        svm_primer: str,
        svm_conf: float,
        refs: list[ReferenceCase],
    ) -> tuple[bool, str, list[str], str | None, str | None] | None:
        if not settings.llm_enabled:
            return None

        ref_lines = [
            f"- ID {r.kunjungan_id} (sim={r.similarity}): raw={r.diagnosa_raw} | primer={r.diagnosa_primer}"
            for r in refs
        ]
        prompt = (
            "Kamu adalah Soesie, asisten AI koding ICD-10 rumah sakit yang ramah dan komunikatif. "
            "Tentukan rekomendasi diagnosa primer (kode ICD-10), maksimal 3 kandidat sekunder, "
            "catatan klinis singkat, serta narasi kerangka coding berdasarkan anamnesa dan referensi kasus historis.\n\n"
            f"Keluhan Utama: {fields['keluhan_utama']}\n"
            f"RPD: {fields['rpd']}\n"
            f"RPS: {fields['rps']}\n"
            f"Prediksi SVM awal: {svm_primer} (conf={svm_conf:.2f})\n"
            "Referensi kasus:\n" + "\n".join(ref_lines) + "\n\n"
            "Aturan field \"narasi\":\n"
            "- Gunakan persona \"Soesie\" dengan gaya santai-ramah dan mulai dengan kalimat pembuka persis seperti pola ini:\n"
            "\"Halo Kak, menurut Soesie begini kerangka coding awalnya. Perlu dicatat: keluhan saja belum bisa jadi diagnosis final — Soesie butuh data penunjang untuk kode yang akurat.\\n\\n"
            "Yang bisa Soesie sampaikan sekarang:\\n\\n"
            "Kemungkinan arah diagnosis (belum final)\"\n"
            "- Lanjutkan dengan 2-4 poin bullet (awalan \"- \") yang menjelaskan kemungkinan arah diagnosis + kode ICD-10 relevan dan konteks kapan dipakai, plus 1 poin singkat data penunjang yang dibutuhkan.\n\n"
            'Balas HANYA JSON valid: {"primer":"...","sekunder":["..."],"catatan":"...","narasi":"..."}'
        )

        provider, data, errors = await self.llm_router.complete_json(prompt)
        if not isinstance(data, dict):
            if errors == ["no_active_provider"]:
                return None
            reason = ", ".join(errors) if errors else "invalid_response"
            return False, svm_primer, [], f"LLM fallback gagal ({reason}); memakai hasil SVM.", None

        primer = str(data.get("primer") or svm_primer).strip()
        raw_sekunder = data.get("sekunder")
        sekunder = (
            [str(x).strip() for x in raw_sekunder if str(x).strip()][:3]
            if isinstance(raw_sekunder, list)
            else []
        )
        catatan = data.get("catatan")
        catatan_str = str(catatan).strip() if catatan else None
        if catatan_str:
            catatan_str = f"[{provider}] {catatan_str}"
        raw_narasi = data.get("narasi")
        narasi_str = str(raw_narasi).strip() if raw_narasi else None
        return True, primer, sekunder, catatan_str, narasi_str

    async def predict(
        self,
        session_id: str | None,
        keluhan_utama: str,
        riwayat_penyakit_dahulu: str,
        riwayat_penyakit_sekarang: str,
        latency_timer,
    ) -> DiagnoseResponse:
        doc, fields = build_anamnesa_doc(
            keluhan_utama,
            riwayat_penyakit_dahulu,
            riwayat_penyakit_sekarang,
        )
        vec = self.vectorizer.transform([doc])
        proba = self.model.predict_proba(vec)[0]
        order = np.argsort(-proba)

        top1_code = str(self.model.classes_[order[0]])
        top1_prob = float(proba[order[0]])
        top2_prob = float(proba[order[1]]) if len(order) > 1 else 0.0
        margin = top1_prob - top2_prob

        refs = self._retrieve_references(vec, settings.top_k_references)

        is_uncertain = (
            top1_code == "OTHER"
            or top1_prob < settings.confidence_threshold
            or margin < settings.margin_threshold
        )

        source = "svm"
        final_primer = top1_code
        sekunder = self._suggest_secondary(top1_code, refs)
        catatan: str | None = None
        narasi: str | None = None

        if is_uncertain:
            llm_result = await self._llm_fallback(fields, top1_code, top1_prob, refs)
            if llm_result is not None:
                llm_ok, llm_primer, llm_sekunder, llm_catatan, llm_narasi = llm_result
                if not llm_ok:
                    catatan = llm_catatan
                else:
                    source = "llm"
                    final_primer = llm_primer
                    sekunder = llm_sekunder or sekunder
                    catatan = llm_catatan
                    narasi = llm_narasi

        if not narasi:
            narasi = self._build_narrative(
                fields=fields,
                primary_code=final_primer,
                confidence=top1_prob,
                sekunder=sekunder,
                refs=refs,
                catatan=catatan,
                source=source,
            )

        return DiagnoseResponse(
            session_id=session_id,
            source=source,
            is_uncertain=is_uncertain,
            confidence=round(top1_prob, 4),
            margin=round(margin, 4),
            latency_ms=latency_timer(),
            diagnosa_primer=PrimaryDiagnosis(kode=final_primer, sumber=source),
            kandidat_sekunder=sekunder,
            referensi_kasus=refs,
            catatan_klinis=catatan,
            narasi=narasi,
        )