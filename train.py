import os
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_score, recall_score

from features import extract_features, load_audio

os.makedirs("models", exist_ok=True)

X, y, groups, records = [], [], [], []
hc_features = []
errors = []

print("Mengekstrak 13 MFCC + Jitter, Shimmer, dan Pitch F0...")

for label_idx, folder_name in enumerate(["HC", "PD"]):
    for file in sorted(glob.glob(f"dataset/{folder_name}/*.wav")):
        try:
            audio, sr = load_audio(file)
            feats, _ = extract_features(audio, sr)
        except Exception as exc:
            errors.append(f"{file}: {exc}")
            continue
        fname = os.path.basename(file)
        raw_id = os.path.splitext(fname)[0].split('_')[0]
        subject_id = f"{folder_name}_{raw_id}"
        
        X.append(feats)
        y.append(label_idx)
        groups.append(subject_id)
        if label_idx == 0:
            hc_features.append(feats)
            
        row = {
            "file": fname,
            "subject_id": subject_id,
            "label": label_idx,
            **{f"mfcc_{i+1}": feats[i] for i in range(13)},
            "jitter_percent": feats[13],
            "shimmer_percent": feats[14],
            "mean_f0_hz": feats[15]
        }
        records.append(row)

if errors:
    print(f"Peringatan: {len(errors)} file dilewati karena audio/fitur tidak valid:")
    for error in errors:
        print(f"- {error}")
if not X:
    raise SystemExit("Tidak ada rekaman yang dapat dipakai. Isi dataset/HC dan dataset/PD dengan file WAV.")
if set(y) != {0, 1}:
    raise SystemExit("Dataset harus memuat rekaman valid untuk kedua kelas: HC dan PD.")

X = np.array(X)
y = np.array(y)
groups = np.array(groups)

hc_baseline = np.mean(hc_features, axis=0)

n_groups = len(np.unique(groups))
n_splits = min(5, n_groups)
if n_splits < 2:
    raise SystemExit("Evaluasi perlu sedikitnya dua subjek unik.")
groups_per_class = {label: len(np.unique(groups[y == label])) for label in (0, 1)}
if min(groups_per_class.values()) < 2:
    raise SystemExit("Setiap kelas perlu sedikitnya dua subjek unik untuk evaluasi subject-wise.")
gkf = GroupKFold(n_splits=n_splits)
model = RandomForestClassifier(n_estimators=100, random_state=42)
try:
    scores = cross_val_score(model, X, y, groups=groups, cv=gkf, scoring="accuracy", error_score="raise")
except ValueError as exc:
    raise SystemExit(f"Validasi subject-wise gagal. Periksa jumlah subjek per kelas: {exc}") from exc

# Out-of-fold predictions provide additional descriptive metrics. They are
# exploratory estimates on this dataset, not clinical validation.
try:
    oof = cross_val_predict(model, X, y, groups=groups, cv=gkf, method="predict")
except ValueError as exc:
    raise SystemExit(f"Prediksi out-of-fold gagal: {exc}") from exc

print(f"Akurasi Validasi Gabungan (Subject-Wise {n_splits}-Fold): {scores.mean()*100:.2f}%")
print(f"Balanced accuracy OOF: {balanced_accuracy_score(y, oof):.3f}")
print(f"Recall/sensitivitas PD OOF: {recall_score(y, oof, pos_label=1, zero_division=0):.3f}")
print(f"Precision PD OOF: {precision_score(y, oof, pos_label=1, zero_division=0):.3f}")
print("Confusion matrix OOF (baris=aktual, kolom=prediksi; urutan label HC, PD):")
cm = confusion_matrix(y, oof, labels=[0, 1])
print(cm)
specificity = cm[0, 0] / cm[0].sum() if cm[0].sum() else 0.0
print(f"Spesifisitas HC OOF: {specificity:.3f}")
print("Catatan: metrik ini bersifat eksploratif dan tidak membuktikan kinerja klinis.")
print(f"Rerata sampel HC -> Jitter: {hc_baseline[13]:.2f}% | Shimmer: {hc_baseline[14]:.2f}% | F0: {hc_baseline[15]:.1f} Hz")

model.fit(X, y)
pd.DataFrame(records).to_csv("models/extracted_mfcc.csv", index=False)
np.save("models/hc_baseline.npy", hc_baseline)
joblib.dump(model, "models/rf_parkinson.pkl")
print("Selesai! Model gabungan tersimpan di folder models/.")
