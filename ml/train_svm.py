from collections import Counter
from pathlib import Path
import sys

import joblib
import mysql.connector
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.preprocessing import build_anamnesa_doc, normalize_jnsrawat, parse_diagnosa_raw, parse_procedure_raw


def fetch_v_anamnesa() -> pd.DataFrame:
    conn = mysql.connector.connect(
        host=settings.db_host,
        port=settings.db_port,
        user=settings.db_user,
        password=settings.db_password,
        database=settings.db_name,
    )
    try:
        query = """
            SELECT
                kunjungan_id,
                keluhan_utama,
                riwayat_penyakit_dahulu,
                riwayat_penyakit_sekarang,
                diagnosa,
                procedure_tindakan,
                total_klaim,
                jnsrawat
            FROM v_anamnesa
            WHERE diagnosa IS NOT NULL AND TRIM(diagnosa) != ''
        """
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute(query)
            return pd.DataFrame(cur.fetchall())
        finally:
            cur.close()
    finally:
        conn.close()


def top_k_accuracy(proba: np.ndarray, classes: np.ndarray, y_true: list[str], k: int) -> float:
    top_k_idx = np.argsort(-proba, axis=1)[:, :k]
    hits = 0
    for row_idx, true_label in enumerate(y_true):
        predicted_labels = classes[top_k_idx[row_idx]]
        if true_label in predicted_labels:
            hits += 1
    return hits / max(len(y_true), 1)


def main() -> None:
    df = fetch_v_anamnesa()

    docs: list[str] = []
    primers: list[str] = []
    secondaries: list[list[str]] = []
    raws: list[str] = []
    procedures: list[list[str]] = []
    procedure_raws: list[str] = []
    total_klaims: list[int | None] = []
    jnsrawats: list[str] = []
    kunjungan_ids: list[object] = []

    for row in df.itertuples(index=False):
        primer, secondary = parse_diagnosa_raw(row.diagnosa)
        if not primer:
            continue
        doc, fields = build_anamnesa_doc(
            row.keluhan_utama,
            row.riwayat_penyakit_dahulu,
            row.riwayat_penyakit_sekarang,
        )
        if all(v == "tidak ada data" for v in fields.values()):
            continue

        proc_raw = str(row.procedure_tindakan).strip() if getattr(row, "procedure_tindakan", None) else ""
        raw_klaim = getattr(row, "total_klaim", None)
        klaim_val = int(raw_klaim) if raw_klaim is not None and pd.notna(raw_klaim) else None
        docs.append(doc)
        primers.append(primer)
        secondaries.append(secondary)
        raws.append(str(row.diagnosa).strip())
        procedures.append(parse_procedure_raw(proc_raw))
        procedure_raws.append(proc_raw)
        total_klaims.append(klaim_val)
        jnsrawats.append(normalize_jnsrawat(getattr(row, "jnsrawat", None)))
        kunjungan_ids.append(row.kunjungan_id)

    if len(docs) < 20:
        raise RuntimeError(f"Data valid terlalu sedikit ({len(docs)} baris).")

    # Kelompokkan kelas jarang ke OTHER agar SVM tidak memaksa menebak long-tail
    counts = Counter(primers)
    labels_svm = [
        code if counts[code] >= settings.min_class_support else "OTHER"
        for code in primers
    ]

    label_counts = Counter(labels_svm)
    can_stratify = min(label_counts.values()) >= 2

    X_train, X_val, y_train, y_val = train_test_split(
        docs,
        labels_svm,
        test_size=0.2,
        random_state=42,
        stratify=labels_svm if can_stratify else None,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=25000,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    base_svm = LinearSVC(C=0.5, class_weight="balanced", random_state=42)
    train_min = min(Counter(y_train).values())
    cv_folds = 3 if train_min >= 3 else 2

    model = CalibratedClassifierCV(estimator=base_svm, cv=cv_folds, method="sigmoid")
    model.fit(X_train_tfidf, y_train)

    val_proba = model.predict_proba(X_val_tfidf)
    val_pred = model.classes_[np.argmax(val_proba, axis=1)]

    top1 = accuracy_score(y_val, val_pred)
    top3 = top_k_accuracy(val_proba, model.classes_, y_val, k=min(3, len(model.classes_)))
    print(f"Rows={len(docs)} | Classes={len(model.classes_)} | Val Top-1={top1:.4f} | Val Top-3={top3:.4f}")

    # Index korpus penuh untuk retrieval referensi kasus historis (tetap membawa diagnosa_raw & procedure_tindakan)
    corpus_matrix = vectorizer.transform(docs)
    corpus_records = [
        {
            "kunjungan_id": kunjungan_ids[i],
            "diagnosa_raw": raws[i],
            "diagnosa_primer": primers[i],
            "diagnosa_sekunder": secondaries[i],
            "procedure_raw": procedure_raws[i],
            "procedure_tindakan": procedures[i],
            "total_klaim": total_klaims[i],
            "jnsrawat": jnsrawats[i],
        }
        for i in range(len(docs))
    ]

    # Hitung statistik sekunder & prosedur per diagnosa primer
    primary_counts: Counter[str] = Counter()
    primary_with_secondary: Counter[str] = Counter()
    secondary_freq: dict[str, Counter[str]] = {}
    procedure_freq: dict[str, Counter[str]] = {}

    for primer, sec_list, proc_list in zip(primers, secondaries, procedures):
        primary_counts[primer] += 1
        if sec_list:
            primary_with_secondary[primer] += 1
        sec_bucket = secondary_freq.setdefault(primer, Counter())
        for code in sec_list:
            if code != primer:
                sec_bucket[code] += 1
        proc_bucket = procedure_freq.setdefault(primer, Counter())
        for code in proc_list:
            proc_bucket[code] += 1

    artifacts_dir = Path(settings.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, artifacts_dir / "vectorizer.joblib")
    joblib.dump(model, artifacts_dir / "svm_model.joblib")
    joblib.dump(
        {
            "matrix": corpus_matrix,
            "records": corpus_records,
            "primary_counts": dict(primary_counts),
            "primary_with_secondary": dict(primary_with_secondary),
            "secondary_freq": {k: dict(v.most_common(5)) for k, v in secondary_freq.items()},
            "procedure_freq": {k: dict(v.most_common(8)) for k, v in procedure_freq.items()},
        },
        artifacts_dir / "corpus_index.joblib",
    )
    print(f"Artefak tersimpan di {artifacts_dir.resolve()}")


if __name__ == "__main__":
    main()