# BioAcoustiX

**Prototipe analisis fitur tuturan untuk eksplorasi machine learning.** Aplikasi menerima rekaman WAV dalam bahasa pilihan dengan tuturan efektif minimal 5 detik, menghitung fitur akustik, lalu menampilkan keluaran model terpilih melalui nested cross-validation dan perbandingan fitur terhadap rerata sampel HC pada data pelatihan.

> **Penting:** proyek ini hanya untuk pembelajaran dan eksplorasi teknis. Aplikasi bukan alat diagnosis, skrining klinis, pemantauan medis, atau penentu pengobatan. Skor model bukan probabilitas seseorang mengidap Parkinson dan tidak boleh digunakan untuk mengambil keputusan kesehatan.

## Status proyek

| Bagian | Status |
| --- | --- |
| Antarmuka Streamlit | Tersedia |
| Rekaman mikrofon dan unggah WAV | Tersedia |
| Ekstraksi fitur audio | Tersedia |
| Artefak model contoh | Disertakan di repositori |
| Lisensi kode | MIT; berkas `LICENSE` di root |
| Dataset audio untuk pelatihan ulang | 37 rekaman baca-teks MDVR-KCL disertakan (21 HC, 16 PD) |
| Validasi klinis | Belum dilakukan |

## Fitur aplikasi

- Merekam atau menerima file `.wav` dengan bahasa dan jenis tuturan pilihan.
- Memeriksa durasi tuturan efektif minimal 5 detik setelah keheningan dipangkas, volume sinyal, dan kelayakan fitur akustik.
- Mengekstrak 13 koefisien MFCC rata-rata, jitter lokal, shimmer lokal, dan pitch F0 rata-rata.
- Menampilkan skor keluaran model untuk kelas PD, ringkasan fitur, grafik MFCC, serta waveform.
- Menampilkan riwayat sesi selama sesi aplikasi aktif. Riwayat akan hilang saat sesi berakhir atau direset.

## Alur pemrosesan

```mermaid
flowchart LR
    A[Rekam atau unggah WAV] --> B[Validasi durasi dan sinyal]
    B --> C[Ekstraksi 13 MFCC, jitter, shimmer, F0]
    C --> D[Model hasil seleksi cross-validation]
    D --> E[Skor model dan visualisasi deskriptif]
```

Pelatihan dan aplikasi memakai fungsi ekstraksi yang sama di `features.py` agar susunan fitur konsisten.

## Teknologi

- Python 3.10 atau 3.11
- Streamlit untuk antarmuka
- Librosa dan SoundFile untuk pemrosesan audio
- Parselmouth/Praat untuk jitter, shimmer, dan pitch
- NumPy, Pandas, dan scikit-learn untuk data serta model
- Plotly untuk grafik
- Joblib untuk memuat dan menyimpan model

## Persiapan dan menjalankan aplikasi

Pastikan Python 3.10 atau 3.11 tersedia. Jalankan perintah berikut dari direktori proyek.

### macOS atau Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Secara bawaan, Streamlit membuka aplikasi di `http://localhost:8501`. Aplikasi membutuhkan kedua artefak berikut:

- `models/speech_model.pkl`
- `models/hc_baseline.npy`

Jangan memuat berkas pickle/joblib dari sumber yang tidak dipercaya karena berkas tersebut dapat menjalankan kode saat dimuat.

## Cara menggunakan

1. Buka aplikasi di browser.
2. Pilih **Mikrofon Langsung** atau **Unggah File** untuk memberi audio WAV dalam bahasa pilihan. Teks bahasa Inggris yang tersedia hanya contoh opsional.
3. Gunakan bahasa dan jenis tuturan yang dipilih dengan suara wajar. Aplikasi mensyaratkan tuturan efektif minimal 5 detik setelah bagian hening dipangkas.
4. Tinjau skor dan fitur sebagai keluaran eksperimen saja.
5. Secara opsional, simpan hasil ke riwayat sesi. Riwayat disimpan sementara di memori sesi Streamlit.

Model dilatih pada subset baca-teks bahasa Inggris. Bahasa dan jenis tuturan lain dapat dimasukkan, tetapi perbedaan bahasa atau tugas menimbulkan pergeseran domain sehingga skor tidak dapat dianggap memiliki validitas yang sama. Jika audio terlalu pendek, terlalu senyap, atau fitur periodik tidak dapat dihitung, aplikasi menampilkan pesan dan tidak memberikan skor.

## Dataset dan pelatihan ulang

Repositori ini menyertakan semua 37 rekaman baca-teks MDVR-KCL: 21 HC dan 16 PD, dengan satu rekaman per subjek. Sumber, atribusi, dan lisensinya dicatat di [`dataset/README.md`](dataset/README.md). CSV di `models/extracted_mfcc.csv` berisi fitur hasil ekstraksi dari data tersebut.

**Kesesuaian tugas:** model dan antarmuka menggunakan tugas baca-teks, bukan fonasi vokal /a/. Contoh teks di aplikasi adalah “The North Wind and the Sun”, salah satu bacaan pada protokol dataset. Data tetap kecil (37 subjek) dan berasal dari satu sumber rekaman; hasil tidak membuktikan model bekerja pada pembicara, perangkat, atau lingkungan lain.

Untuk melatih ulang, siapkan WAV berlabel dan metadata eksplisit. Nilai `file` adalah jalur relatif terhadap `dataset/`:

```text
dataset/
├── metadata.csv
├── HC/
│   ├── HC001_sesi1.wav
│   └── HC001_sesi2.wav
└── PD/
    └── PD001_sesi1.wav
```

Contoh isi `dataset/metadata.csv`:

```csv
file,subject_id,label
HC/HC001_sesi1.wav,HC001,HC
HC/HC001_sesi2.wav,HC001,HC
PD/PD001_sesi1.wav,PD001,PD
```

Ketentuan penting:

- `label` harus bernilai `HC` atau `PD` sesuai label dataset sumber.
- `subject_id` harus anonim dan konsisten untuk semua rekaman orang yang sama. Skrip memakai kolom ini secara langsung, bukan menebak ID dari nama file.
- `file` harus menunjuk ke file WAV di dalam folder `dataset/`; jalur di luar folder ditolak. Untuk dibandingkan dengan model yang ada, rekaman harus berupa baca-teks bahasa Inggris dengan protokol yang sama.
- Setiap kelas perlu memiliki beberapa subjek unik. Satu `subject_id` tidak boleh muncul pada kedua label.
- Pastikan sumber, izin/lisensi, definisi label, dan protokol perekaman dataset terdokumentasi.
- Gunakan ulang dataset hanya sesuai lisensinya. Jangan tambahkan metadata identitas atau rekaman lain ke repositori publik tanpa izin/lisensi yang sesuai.

Setelah dataset tersedia, aktifkan lingkungan virtual dan jalankan:

```bash
python train.py
```

Skrip akan melewati dan melaporkan file yang gagal dibaca atau tidak menghasilkan fitur valid. Pelatihan berhenti bila data valid tidak tersedia untuk kedua kelas, subjek tidak cukup untuk evaluasi, atau evaluasi subject-wise gagal. Jika berhasil, skrip memperbarui:

- `models/extracted_mfcc.csv`
- `models/hc_baseline.npy`
- `models/speech_model.pkl`

### Evaluasi model

Skrip memakai `StratifiedGroupKFold` untuk menjaga rekaman dari satu subjek tetap bersama sambil mempertahankan proporsi kelas sebisa mungkin. Skrip mencetak akurasi, balanced accuracy, sensitivitas, precision, spesifisitas, dan confusion matrix dari prediksi out-of-fold.

Training membandingkan Logistic Regression, SVM, Random Forest, dan Extra Trees dengan nested cross-validation subject-wise. Model dan parameter dipilih di fold pelatihan, sedangkan fold luar hanya dipakai untuk estimasi. Dalam 3 pengulangan × 5 fold, OOF gabungan menghasilkan akurasi 66,67%, balanced accuracy 0,657, sensitivitas PD 0,583, precision PD 0,622, dan spesifisitas HC 0,730. Rerata balanced accuracy antar-fold 0,667 ± 0,178 menunjukkan variasi hasil yang besar. Model yang dipilih saat pelatihan akhir adalah Extra Trees.

Metrik tersebut hanya estimasi eksploratif pada dataset yang dipakai. Dataset kecil dapat menghasilkan angka yang tidak stabil. Sebelum mengklaim model dapat digunakan secara umum, evaluasi perlu dilakukan pada subjek independen dan, bila memungkinkan, pada sumber rekaman lain yang tidak dipakai selama pelatihan.

### Menyiapkan evaluasi eksternal

`evaluate_external.py` mengevaluasi model tersimpan tanpa melatih ulang atau memilih parameter dari data eksternal. Gunakan WAV baca-teks bahasa Inggris dengan tuturan efektif minimal 30 detik; catat satu baris per rekaman dalam metadata berikut format [`dataset/external-metadata-template.csv`](dataset/external-metadata-template.csv):

```csv
file,subject_id,label
HC/EXT_HC001_read1.wav,external_cohort_HC001,HC
PD/EXT_PD001_read1.wav,external_cohort_PD001,PD
```

Simpan berkas evaluasi di luar repo agar rekaman dan metadata eksternal tidak terunggah:

```text
/path/ke/kohort-eksternal/
├── metadata.csv
├── HC/*.wav
└── PD/*.wav
```

Jalankan dari direktori proyek:

```bash
python evaluate_external.py \
  --data-dir /path/ke/kohort-eksternal \
  --metadata /path/ke/kohort-eksternal/metadata.csv \
  --output /path/ke/laporan/evaluasi-eksternal.json
```

Evaluator akan menghentikan proses jika metadata tidak valid, file tidak dapat diproses, label tidak mencakup kedua kelas, atau ID subjek beririsan dengan metadata pelatihan yang tersedia. Jika ada beberapa rekaman per orang, evaluator merata-ratakan skor per orang sebelum menghitung metrik. Ambang PD dipatok 0,5; interval kepercayaan persentil 95% dihitung dengan bootstrap per subjek yang distratifikasi menurut kelas. Data eksternal tidak boleh dipakai untuk mengubah model, fitur, atau ambang lalu hasilnya tetap disebut evaluasi eksternal.

Sebelum menjalankan, pastikan dataset benar-benar berasal dari kohort independen, identitas lintas-sumber sudah diperiksa, label memiliki dasar yang jelas, penggunaan dan lisensi mengizinkan analisis, serta tugas/bahasa rekaman cocok. ID peserta harus konsisten dan unik lintas-sumber; pemeriksaan otomatis hanya dapat mendeteksi ID yang sama persis. Dataset dengan bahasa atau tugas berbeda dapat dipakai untuk menguji pergeseran domain, tetapi tidak menjadi pembandingan langsung yang setara dengan baca-teks bahasa Inggris. Jumlah peserta per kelas perlu memadai; interval dapat sangat lebar jika sampelnya kecil.

## Struktur direktori

```text
.
├── app.py                       # Antarmuka dan analisis rekaman
├── features.py                  # Ekstraksi fitur bersama
├── train.py                     # Ekstraksi dataset dan pelatihan model
├── evaluate_external.py         # Evaluasi beku pada kohort eksternal
├── requirements.txt             # Dependensi Python
├── dataset/
│   ├── README.md                # Sumber, atribusi, dan lisensi dataset
│   ├── metadata.csv             # Indeks rekaman/subjek/label
│   ├── external-metadata-template.csv # Template indeks evaluasi eksternal
│   ├── HC/                      # Rekaman kontrol dari subset MDVR-KCL
│   └── PD/                      # Rekaman PD dari subset MDVR-KCL
└── models/
    ├── speech_model.pkl          # Model terpilih lewat cross-validation
    ├── hc_baseline.npy          # Rerata fitur HC untuk visualisasi
    └── extracted_mfcc.csv       # Contoh tabel hasil ekstraksi
```

## Batasan dan privasi

- Skor `predict_proba` belum dikalibrasi; tampilannya dalam persen tidak menjadikannya probabilitas diagnosis.
- Fitur dipengaruhi mikrofon, jarak, ruangan, kebisingan, protokol rekaman, dan karakteristik pembicara.
- Rerata HC dan selisih MFCC hanya pembanding deskriptif dari data pelatihan, bukan rentang normal klinis.
- Proyek ini belum menjalani validasi klinis atau persetujuan sebagai perangkat medis.
- Saat aplikasi dijalankan lokal, proses analisis berlangsung pada lingkungan lokal. Jika aplikasi di-hosting, file audio dikirim ke server hosting untuk diproses; pertimbangkan persetujuan dan aturan privasi sebelum mengunggah rekaman.
- Riwayat sesi hanya disimpan di memori Streamlit dan tidak dirancang sebagai rekam medis permanen.

## Pemecahan masalah

| Masalah | Yang perlu diperiksa |
| --- | --- |
| `ModuleNotFoundError` | Pastikan virtual environment aktif dan jalankan `python -m pip install -r requirements.txt`. |
| Artefak model tidak ditemukan | Pastikan `models/speech_model.pkl` dan `models/hc_baseline.npy` ada. |
| Audio terlalu pendek |  Pastikan tuturan efektif sekurangnya 5 detik setelah keheningan dipangkas. |
| Fitur akustik tidak valid | Coba rekaman baca-teks yang jelas, tidak terlalu senyap, dan tanpa musik atau suara orang lain. |
| Pelatihan berhenti karena data | Pastikan folder HC dan PD berisi WAV valid dari beberapa subjek unik per kelas. |
| Port 8501 sudah dipakai | Jalankan `streamlit run app.py --server.port 8502`. |

## Kontribusi

Perubahan kode, dokumentasi, dan perbaikan reproduksibilitas dapat diajukan sebagai pull request. Sertakan ringkasan perubahan dan cara memverifikasinya. Jangan menyertakan rekaman suara atau data kesehatan pribadi dalam pull request.

## Lisensi

Kode sumber proyek (`app.py`, `features.py`, `train.py`, dan `evaluate_external.py`) dilisensikan di bawah [MIT License](LICENSE). Berkas lisensi ini tidak menggantikan lisensi pihak ketiga.

Rekaman MDVR-KCL dan metadata dataset mengikuti lisensi sumber [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); atribusi dan perubahan yang dibuat di repositori ini dijelaskan di [`dataset/README.md`](dataset/README.md). Lisensi MIT proyek tidak melisensikan ulang rekaman, metadata, atau artefak yang berasal dari dataset. Periksa ketentuan sumber dan pertahankan atribusi saat menggunakan kembali data atau artefak turunannya.
