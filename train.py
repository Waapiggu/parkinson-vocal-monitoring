"""Train the exploratory voice model from WAVs indexed by dataset/metadata.csv."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score

from features import extract_features, load_audio


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
METADATA_PATH = DATASET_DIR / "metadata.csv"
REQUIRED_COLUMNS = {"file", "subject_id", "label"}
LABEL_TO_INT = {"HC": 0, "PD": 1}


def load_metadata():
    if not METADATA_PATH.is_file():
        raise SystemExit(
            "Metadata tidak ditemukan. Buat dataset/metadata.csv dengan kolom "
            "file,subject_id,label; lihat README.md."
        )

    metadata = pd.read_csv(METADATA_PATH, dtype=str).fillna("")
    missing_columns = REQUIRED_COLUMNS.difference(metadata.columns)
    if missing_columns:
        raise SystemExit(f"Kolom metadata wajib belum ada: {', '.join(sorted(missing_columns))}")

    metadata = metadata[["file", "subject_id", "label"]].copy()
    for column in ("file", "subject_id", "label"):
        metadata[column] = metadata[column].astype(str).str.strip()
    metadata["label"] = metadata["label"].str.upper()

    if metadata.empty:
        raise SystemExit("dataset/metadata.csv tidak memiliki baris rekaman.")
    if (metadata == "").any().any():
        raise SystemExit("Metadata memiliki nilai kosong. Isi file, subject_id, dan label di setiap baris.")
    if metadata["file"].duplicated().any():
        duplicates = metadata.loc[metadata["file"].duplicated(), "file"].tolist()
        raise SystemExit(f"File tercantum lebih dari sekali di metadata: {duplicates[:5]}")
    if not metadata["label"].isin(LABEL_TO_INT).all():
        bad_labels = sorted(set(metadata.loc[~metadata["label"].isin(LABEL_TO_INT), "label"]))
        raise SystemExit(f"Label harus HC atau PD; ditemukan: {bad_labels}")

    labels_per_subject = metadata.groupby("subject_id")["label"].nunique()
    if (labels_per_subject > 1).any():
        subjects = labels_per_subject[labels_per_subject > 1].index.tolist()
        raise SystemExit(f"ID subjek memiliki label HC dan PD sekaligus: {subjects[:5]}")
    return metadata


def resolve_audio_path(relative_path):
    path = (DATASET_DIR / relative_path).resolve()
    try:
        path.relative_to(DATASET_DIR.resolve())
    except ValueError as exc:
        raise ValueError("Jalur file harus berada di dalam folder dataset.") from exc
    if path.suffix.lower() != ".wav":
        raise ValueError("File audio harus berformat .wav.")
    if not path.is_file():
        raise ValueError("File WAV tidak ditemukan.")
    return path


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()
    X, y, groups, records = [], [], [], []
    errors = []

    print("Mengekstrak 13 MFCC + Jitter, Shimmer, dan Pitch F0...")
    for row in metadata.itertuples(index=False):
        try:
            audio_path = resolve_audio_path(row.file)
            audio, sr = load_audio(str(audio_path))
            features, _ = extract_features(audio, sr)
        except Exception as exc:
            errors.append(f"{row.file}: {exc}")
            continue

        label = LABEL_TO_INT[row.label]
        X.append(features)
        y.append(label)
        groups.append(row.subject_id)
        records.append(
            {
                "file": row.file,
                "subject_id": row.subject_id,
                "label": label,
                **{f"mfcc_{i + 1}": features[i] for i in range(13)},
                "jitter_percent": features[13],
                "shimmer_percent": features[14],
                "mean_f0_hz": features[15],
            }
        )

    if errors:
        print(f"Peringatan: {len(errors)} rekaman dilewati karena audio/fitur tidak valid:")
        for error in errors:
            print(f"- {error}")
    if not X:
        raise SystemExit("Tidak ada rekaman valid. Periksa WAV dan dataset/metadata.csv.")

    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    if set(y) != set(LABEL_TO_INT.values()):
        raise SystemExit("Dataset valid harus mencakup kedua kelas: HC dan PD.")

    groups_per_class = {
        label: len(np.unique(groups[y == label])) for label in LABEL_TO_INT.values()
    }
    n_splits = min(5, *groups_per_class.values())
    if n_splits < 2:
        raise SystemExit("Evaluasi perlu sedikitnya dua subjek unik di setiap kelas.")

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(cv.split(X, y, groups))
    for fold_index, (train_index, test_index) in enumerate(splits, start=1):
        if len(np.unique(y[train_index])) < 2 or len(np.unique(y[test_index])) < 2:
            raise SystemExit(
                f"Fold {fold_index} tidak mencakup kedua kelas. Tambah subjek atau seimbangkan metadata."
            )

    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    try:
        scores = cross_val_score(model, X, y, cv=splits, scoring="accuracy", error_score="raise")
        oof = cross_val_predict(model, X, y, cv=splits, method="predict")
    except ValueError as exc:
        raise SystemExit(f"Evaluasi subject-wise gagal: {exc}") from exc

    print(f"Akurasi subject-wise {n_splits}-fold: {scores.mean() * 100:.2f}%")
    print(f"Balanced accuracy OOF: {balanced_accuracy_score(y, oof):.3f}")
    print(f"Sensitivitas PD OOF: {recall_score(y, oof, pos_label=1, zero_division=0):.3f}")
    print(f"Precision PD OOF: {precision_score(y, oof, pos_label=1, zero_division=0):.3f}")
    cm = confusion_matrix(y, oof, labels=[0, 1])
    print("Confusion matrix OOF (aktual × prediksi; HC, PD):")
    print(cm)
    specificity = cm[0, 0] / cm[0].sum() if cm[0].sum() else 0.0
    print(f"Spesifisitas HC OOF: {specificity:.3f}")
    print("Metrik ini eksploratif dan bukan bukti validasi klinis.")

    hc_baseline = X[y == 0].mean(axis=0)
    model.fit(X, y)
    pd.DataFrame(records).to_csv(MODEL_DIR / "extracted_mfcc.csv", index=False)
    np.save(MODEL_DIR / "hc_baseline.npy", hc_baseline)
    joblib.dump(model, MODEL_DIR / "rf_parkinson.pkl")
    print("Model dan baseline tersimpan di folder models/.")


if __name__ == "__main__":
    main()
