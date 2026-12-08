"""Shared audio feature extraction for training and inference."""

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call


SAMPLE_RATE = 22_050
N_MFCC = 13
FEATURE_COUNT = N_MFCC + 3


def extract_features(y, sr=SAMPLE_RATE, min_duration=0.5):
    """Return (features, trimmed_audio); raise ValueError for unusable audio."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Audio kosong atau format sinyal tidak valid.")

    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < sr * min_duration:
        raise ValueError(f"Audio efektif harus berdurasi minimal {min_duration:g} detik.")
    if float(np.sqrt(np.mean(y_trimmed**2))) < 1e-5:
        raise ValueError("Audio terlalu senyap untuk dianalisis.")

    mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=N_MFCC)
    mfcc_mean = np.mean(mfcc, axis=1)
    sound = parselmouth.Sound(y_trimmed, sampling_frequency=sr)
    pitch = call(sound, "To Pitch", 0.0, 75, 600)
    mean_f0 = call(pitch, "Get mean", 0, 0, "Hertz")
    point_process = call(sound, "To PointProcess (periodic, cc)", 75, 600)
    jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    shimmer = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100

    features = np.concatenate([mfcc_mean, [jitter, shimmer, mean_f0]]).astype(float)
    if features.shape != (FEATURE_COUNT,) or not np.isfinite(features).all() or min(jitter, shimmer, mean_f0) <= 0:
        raise ValueError("Fitur akustik tidak dapat dihitung dengan andal. Coba rekam ulang.")
    return features, y_trimmed


def load_audio(path):
    """Load a file using the same sample rate as the application."""
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return y, sr
