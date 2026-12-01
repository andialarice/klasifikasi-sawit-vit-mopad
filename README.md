# Klasifikasi Kesehatan Pohon Sawit pada Citra UAV MOPAD dengan ViT-B/16

Tugas Pengganti Ujian Tengah Semester (UTS), Mata Kuliah Dasar Kecerdasan Artificial
Kelompok 3, Program Studi Informatika, Universitas Mulawarman, 2026

Repositori ini berisi kode program untuk mengklasifikasikan lima kondisi pohon kelapa sawit (Healthy, Small, Yellow, Grass, dan Dead) dari crop tajuk pada citra UAV dataset MOPAD menggunakan transfer learning Vision Transformer ViT-B/16 (`google/vit-base-patch16-224-in21k`).

## Anggota Kelompok

| No | Nama | NIM |
|---|---|---|
| 1 | Muh Ghazy Daffa Sampe | 2309106063 |
| 2 | Andi Muhammad Alarice Haekal | 2509106083 |
| 3 | Aryasatya Rakha Phanyputra | 2509106066 |
| 4 | Nuril Akmal | 2509106074 |
| 5 | Muhammad Ihsan Rosadi | 2509106081 |
| 6 | Ulung Priskeaji Bintang Ramadhan | 2509106051 |
| 7 | Clive Owen Surianto | 2509106053 |
| 8 | Nathanael Larry Glasia | 2509106068 |
| 9 | Nuur Rahman Fadlilah | 2509106056 |
| 10 | Ahmad Mujahid | 2509106059 |
| 11 | Christian Laga Lewo Maran | 2509106058 |
| 12 | Muhammad Naufal Abimar | 2509106050 |
| 13 | Muhammad Noval Arifinnur | 2509106079 |
| 14 | Hammam Syamil | 2509106073 |
| 15 | Arif Abdurrahman Siddiq | 2509106064 |
| 16 | Zeinal Abidin | 2509106075 |
| 17 | Mahdi Sarwan Abdullah | 2509106067 |
| 18 | Aditya Nur Atha | 2509106082 |

## Isi Repositori

| Berkas | Isi |
|---|---|
| `notebooks/01_Eksperimen_1_dan_2.ipynb` | Pemahaman data, pemeriksaan integritas, EDA, crop RoI, Eksperimen 1 (pembagian per foto, fine-tuning tiga epoch), dan Eksperimen 2 (uji lintas area, Run A dan Run B) |
| `notebooks/02_Tuning_Learning_Rate_Eksperimen_3.ipynb` | Eksperimen 3: tuning learning rate (1e-4, 5e-5, 2e-5) dengan data latih, validasi, dan uji dari tiga area berbeda, lalu evaluasi Run A dan Run B |
| `hasil_tuning/` | Keluaran Eksperimen 3: tabel CSV hasil tuning dan metrik, grafik tuning, serta confusion matrix |
| `requirements.txt` | Daftar pustaka Python yang digunakan |

## Dataset

Dataset yang digunakan adalah MOPAD (Multi-class Oil PAlm Detection) dari Zheng et al. (2021), yang tersedia secara publik di <https://github.com/rs-dl/MOPAD>. Dataset tidak disertakan di repositori ini karena ukurannya besar.

Notebook mengharapkan struktur folder berikut di Google Drive:

```
MyDrive/
└── DKA TUGAS/
    ├── uav_palm_data/        (annotations/, train2017/, val2017/ dari rilis MOPAD)
    └── tabel_pohon.csv       (dibuat oleh notebook 01, satu baris per pohon)
```

## Cara Menjalankan

1. Buka notebook di Google Colab (File, lalu Upload notebook).
2. Pilih GPU: Runtime, Change runtime type, lalu pilih GPU (kelompok kami memakai NVIDIA L4).
3. Pastikan struktur folder `DKA TUGAS` seperti di atas tersedia di Google Drive akun yang dipakai.
4. Jalankan `01_Eksperimen_1_dan_2.ipynb` terlebih dahulu untuk membuat `tabel_pohon.csv`, lalu `02_Tuning_Learning_Rate_Eksperimen_3.ipynb`.

## Ringkasan Hasil

| Eksperimen | Pembagian data | Akurasi uji | F1-score macro uji |
|---|---|---|---|
| Eksperimen 1 | Per foto, terdapat irisan spasial | 0,99995 | 0,99997 |
| Eksperimen 2, Run A | Uji pada area 44000_16000 | 0,9370 | 0,4973 |
| Eksperimen 2, Run B (augmentasi + bobot kelas) | Uji pada area 44000_16000 | 0,9410 | 0,5299 |
| Eksperimen 3, Run A | Latih, validasi, dan uji dari tiga area | 0,9202 | 0,4349 |
| Eksperimen 3, Run B (augmentasi + bobot kelas) | Latih, validasi, dan uji dari tiga area | 0,8886 | 0,4669 |

Tuning pada Eksperimen 3 memilih learning rate 5e-5 berdasarkan F1-score macro validasi tertinggi (0,4170). Pembahasan lengkap terdapat pada laporan kelompok.

## Referensi

- Zheng, J., et al. (2021). Growing status observation for oil palm trees using Unmanned Aerial Vehicle (UAV) images. ISPRS Journal of Photogrammetry and Remote Sensing, 173, 95-121.
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. ICLR.
- Repositori dataset MOPAD: <https://github.com/rs-dl/MOPAD>
