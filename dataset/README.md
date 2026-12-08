# Dataset audio

Folder ini berisi 37 rekaman baca-teks (21 HC dan 16 PD; satu rekaman per subjek) dari **Mobile Device Voice Recordings at King's College London (MDVR-KCL)**. Rekaman dialog spontan tidak disertakan. `metadata.csv` mencatat nama file, ID subjek dataset, dan label kelas.

## Sumber dan atribusi

Jaeger, H., Trivedi, D., & Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.2867215 (record versi: https://zenodo.org/records/2867216).

Lisensi rekaman dataset: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Pertahankan atribusi berikut saat membagikan ulang rekaman atau metadata:

> Jaeger, H., Trivedi, D., & Stadtschnitzer, M. (2019). *Mobile Device Voice Recordings at King's College London (MDVR-KCL) from both early and advanced Parkinson's disease patients and healthy controls* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.2867215

Perubahan yang dibuat di repositori ini: hanya folder `ReadText` yang digunakan, rekaman disusun ke folder `HC/` dan `PD/`, dan indeks `metadata.csv` ditambahkan untuk pelatihan. File HC ID22 memakai nama `ID22_hc_0_0_0.wav` sesuai nama pada folder `ReadText` sumber. Lisensi MIT di root repo hanya berlaku untuk kode sumber proyek; lisensi data pihak ketiga tetap mengikuti CC BY 4.0.

## Batasan

Ini subset dari dataset sumber, bukan kumpulan lengkap. Rekaman adalah baca-teks; jangan menyamakan hasil pada tugas ini dengan hasil pada fonasi vokal /a/ atau menggunakannya untuk diagnosis. Lihat batasan model di README utama.
