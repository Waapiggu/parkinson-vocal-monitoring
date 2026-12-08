"""Evaluate the frozen model on a separate, participant-level WAV cohort.

This script does not fit or tune the model. It averages recording-level class
probabilities per participant, uses a fixed 0.5 threshold, and bootstraps
participants within class for descriptive 95% percentile intervals.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from features import FEATURE_COUNT, extract_features, load_audio


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "speech_model.pkl"
TRAIN_METADATA_PATH = ROOT / "dataset" / "metadata.csv"
REQUIRED_COLUMNS = {"file", "subject_id", "label"}
LABEL_TO_INT = {"HC": 0, "PD": 1}
BOOTSTRAP_REPLICATES = 2000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluasi model BioAcoustiX pada kohort WAV eksternal yang belum dipakai saat pelatihan."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder data eksternal berisi WAV.")
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="CSV dengan kolom file,subject_id,label; file relatif terhadap --data-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("external-evaluation.json"),
        help="Lokasi laporan JSON (default: external-evaluation.json).",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Seed bootstrap untuk reproduksibilitas.")
    return parser.parse_args()


def load_external_metadata(metadata_path):
    metadata = pd.read_csv(metadata_path, dtype=str).fillna("")
    missing = REQUIRED_COLUMNS.difference(metadata.columns)
    if missing:
        raise ValueError(f"Kolom metadata belum ada: {', '.join(sorted(missing))}")
    metadata = metadata[["file", "subject_id", "label"]].copy()
    for column in REQUIRED_COLUMNS:
        metadata[column] = metadata[column].astype(str).str.strip()
    metadata["label"] = metadata["label"].str.upper()

    if metadata.empty or (metadata == "").any().any():
        raise ValueError("Metadata kosong atau memiliki nilai wajib yang kosong.")
    if metadata["file"].duplicated().any():
        raise ValueError("Setiap jalur WAV hanya boleh tercantum satu kali di metadata.")
    if not metadata["label"].isin(LABEL_TO_INT).all():
        raise ValueError("Label harus HC atau PD.")
    if metadata.groupby("subject_id")["label"].nunique().gt(1).any():
        raise ValueError("Satu subject_id tidak boleh memiliki label HC dan PD sekaligus.")
    if set(metadata["label"]) != set(LABEL_TO_INT):
        raise ValueError("Kohort eksternal harus memiliki kedua kelas, HC dan PD.")
    return metadata


def resolve_audio_path(data_dir, relative_path):
    root = data_dir.resolve()
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path audio harus berada di dalam --data-dir: {relative_path}") from exc
    if path.suffix.lower() != ".wav" or not path.is_file():
        raise ValueError(f"WAV tidak ditemukan atau format bukan WAV: {relative_path}")
    return path


def load_model():
    model = joblib.load(MODEL_PATH)
    classifier = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if getattr(classifier, "n_features_in_", None) != FEATURE_COUNT:
        raise ValueError("Model tersimpan tidak cocok dengan jumlah fitur ekstraksi saat ini.")
    classes = list(classifier.classes_)
    if 0 not in classes or 1 not in classes:
        raise ValueError("Model harus mendukung kedua kelas: HC (0) dan PD (1).")
    return model, classes.index(1)


def participant_metrics(frame):
    y_true = frame["label"].to_numpy(dtype=int)
    probability = frame["probability_pd"].to_numpy(dtype=float)
    y_pred = (probability >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity_pd": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity_hc": float(tn / (tn + fp)) if tn + fp else None,
        "precision_pd": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "confusion_matrix_hc_pd": matrix.tolist(),
    }


def bootstrap_intervals(frame, seed):
    rng = np.random.default_rng(seed)
    by_class = {
        label: frame.loc[frame["label"] == label].reset_index(drop=True)
        for label in (0, 1)
    }
    if min(len(group) for group in by_class.values()) < 2:
        return None

    samples = {name: [] for name in ("balanced_accuracy", "sensitivity_pd", "specificity_hc", "roc_auc")}
    for _ in range(BOOTSTRAP_REPLICATES):
        draw = pd.concat(
            [group.iloc[rng.integers(0, len(group), size=len(group))] for group in by_class.values()],
            ignore_index=True,
        )
        metrics = participant_metrics(draw)
        for name in samples:
            samples[name].append(metrics[name])
    return {
        name: [float(value) for value in np.percentile(values, [2.5, 97.5])]
        for name, values in samples.items()
    }


def main():
    args = parse_args()
    metadata = load_external_metadata(args.metadata)

    if TRAIN_METADATA_PATH.is_file():
        training = pd.read_csv(TRAIN_METADATA_PATH, dtype=str).fillna("")
        if "subject_id" in training and set(metadata["subject_id"]) & set(training["subject_id"].str.strip()):
            raise ValueError(
                "Ada subject_id eksternal yang juga muncul pada metadata pelatihan. "
                "Periksa identitas lintas-kohort dan pastikan tidak ada subjek yang sama."
            )

    model, positive_index = load_model()
    data_dir = args.data_dir.resolve()
    records = []
    for row in metadata.itertuples(index=False):
        audio_path = resolve_audio_path(data_dir, row.file)
        audio, sample_rate = load_audio(str(audio_path))
        features, _ = extract_features(audio, sample_rate, min_duration=30.0)
        probability = float(model.predict_proba([features])[0][positive_index])
        records.append({"subject_id": row.subject_id, "label": LABEL_TO_INT[row.label], "probability_pd": probability})

    per_record = pd.DataFrame(records)
    participants = (
        per_record.groupby("subject_id", as_index=False)
        .agg(label=("label", "first"), probability_pd=("probability_pd", "mean"))
    )
    if set(participants["label"]) != {0, 1}:
        raise ValueError("Setelah pengelompokan, kohort eksternal harus tetap memiliki kedua kelas.")

    report = {
        "evaluation_type": "external_participant_level",
        "model_path": "models/speech_model.pkl",
        "n_recordings": int(len(per_record)),
        "n_participants": int(len(participants)),
        "participants_hc": int((participants["label"] == 0).sum()),
        "participants_pd": int((participants["label"] == 1).sum()),
        "aggregation": "mean probability per participant",
        "threshold_pd": 0.5,
        "metrics": participant_metrics(participants),
        "bootstrap_95_percentile_ci": bootstrap_intervals(participants, args.seed),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": args.seed,
        "caveat": (
            "Exploratory external evaluation only. Confirm cohort independence, task/language compatibility, "
            "label provenance, consent, and license before interpretation. Not clinical validation."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nLaporan tersimpan: {args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Evaluasi eksternal dihentikan: {exc}") from exc
