"""Train the exploratory voice model from WAVs indexed by dataset/metadata.csv."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import extract_features, load_audio


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "speech_model.pkl"
METADATA_PATH = DATASET_DIR / "metadata.csv"
REQUIRED_COLUMNS = {"file", "subject_id", "label"}
LABEL_TO_INT = {"HC": 0, "PD": 1}
REPEATED_CV_SEEDS = (42, 73, 101)
PARAM_GRID = [
    {
        "scale": [StandardScaler()],
        "model": [LogisticRegression(max_iter=3000, class_weight="balanced")],
        "model__C": [0.1, 1, 10],
    },
    {
        "scale": [StandardScaler()],
        "model": [CalibratedClassifierCV(
            estimator=SVC(class_weight="balanced"), method="sigmoid", cv=3, ensemble=False
        )],
        "model__estimator__C": [0.1, 1, 10],
    },
    {
        "model": [
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", n_jobs=1, random_state=42
            )
        ],
        "model__max_depth": [3, None],
        "model__min_samples_leaf": [2, 4],
    },
    {
        "model": [
            ExtraTreesClassifier(
                n_estimators=300, class_weight="balanced", n_jobs=1, random_state=42
            )
        ],
        "model__max_depth": [3, None],
        "model__min_samples_leaf": [2, 4],
    },
]


def make_search(X, y, groups, random_state, n_splits=3):
    groups_per_class = [len(np.unique(groups[y == label])) for label in LABEL_TO_INT.values()]
    n_splits = min(n_splits, *groups_per_class)
    if n_splits < 2:
        raise SystemExit("Nested validasi memerlukan sedikitnya dua subjek per kelas.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(splitter.split(X, y, groups))
    estimator = Pipeline([("scale", "passthrough"), ("model", ExtraTreesClassifier())])
    return GridSearchCV(
        estimator,
        PARAM_GRID,
        scoring="balanced_accuracy",
        cv=splits,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )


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

    groups_per_class = {label: len(np.unique(groups[y == label])) for label in LABEL_TO_INT.values()}
    n_splits = min(5, *groups_per_class.values())
    if n_splits < 2:
        raise SystemExit("Evaluasi perlu sedikitnya dua subjek unik di setiap kelas.")

    print(
        "Perbandingan nested subject-wise: 3 pengulangan × 5 fold; "
        "model dan parameter dipilih di fold pelatihan."
    )
    oof_actual, oof_predictions, fold_balanced_scores = [], [], []
    for seed in REPEATED_CV_SEEDS:
        outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_index, (train_index, test_index) in enumerate(outer.split(X, y, groups), start=1):
            if len(np.unique(y[train_index])) < 2 or len(np.unique(y[test_index])) < 2:
                raise SystemExit(
                    f"Fold {fold_index} tidak mencakup kedua kelas. Tambah subjek atau seimbangkan metadata."
                )
            if set(groups[train_index]) & set(groups[test_index]):
                raise SystemExit("Kebocoran subjek ditemukan antara fold train dan evaluasi.")

            search = make_search(
                X[train_index],
                y[train_index],
                groups[train_index],
                random_state=seed + fold_index,
            )
            search.fit(X[train_index], y[train_index])
            predictions = search.best_estimator_.predict(X[test_index])
            oof_actual.extend(y[test_index].tolist())
            oof_predictions.extend(predictions.tolist())
            fold_balanced_scores.append(balanced_accuracy_score(y[test_index], predictions))

    oof_actual = np.asarray(oof_actual)
    oof_predictions = np.asarray(oof_predictions)
    accuracy = np.mean(oof_actual == oof_predictions)
    print(f"Akurasi OOF berulang: {accuracy * 100:.2f}%")
    print(
        "Balanced accuracy OOF: "
        f"{balanced_accuracy_score(oof_actual, oof_predictions):.3f} "
        f"(rerata fold {np.mean(fold_balanced_scores):.3f} ± {np.std(fold_balanced_scores):.3f})"
    )
    print(
        "Sensitivitas PD OOF: "
        f"{recall_score(oof_actual, oof_predictions, pos_label=1, zero_division=0):.3f}"
    )
    print(
        "Precision PD OOF: "
        f"{precision_score(oof_actual, oof_predictions, pos_label=1, zero_division=0):.3f}"
    )
    cm = confusion_matrix(oof_actual, oof_predictions, labels=[0, 1])
    print("Confusion matrix OOF berulang (aktual × prediksi; HC, PD):")
    print(cm)
    specificity = cm[0, 0] / cm[0].sum() if cm[0].sum() else 0.0
    print(f"Spesifisitas HC OOF: {specificity:.3f}")
    print("Metrik ini eksploratif dan bukan bukti validasi klinis.")

    final_search = make_search(X, y, groups, random_state=2026, n_splits=n_splits)
    final_search.fit(X, y)
    model = final_search.best_estimator_
    selected_model = model.named_steps["model"]
    selected_params = {
        key.split("__", 1)[1]: value
        for key, value in final_search.best_params_.items()
        if key.startswith("model__")
    }
    print(f"Model final: {type(selected_model).__name__}; parameter: {selected_params}")

    hc_baseline = X[y == 0].mean(axis=0)
    pd.DataFrame(records).to_csv(MODEL_DIR / "extracted_mfcc.csv", index=False)
    np.save(MODEL_DIR / "hc_baseline.npy", hc_baseline)
    joblib.dump(model, MODEL_PATH)
    print("Model dan baseline tersimpan di folder models/.")


if __name__ == "__main__":
    main()
