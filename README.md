# Klasifikasi Kesehatan Pohon Sawit pada Citra UAV MOPAD dengan ViT-B/16

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Google Colab](https://img.shields.io/badge/Google%20Colab-GPU%20L4-F9AB00?logo=googlecolab&logoColor=white)

Repositori ini berisi kode program Tugas Pengganti Ujian Tengah Semester (UTS) Mata Kuliah Dasar Kecerdasan Artificial, Kelompok 3, Program Studi Informatika, Universitas Mulawarman, tahun 2026.

Penelitian ini mengklasifikasikan kondisi pohon kelapa sawit dari citra tajuk hasil *crop* pada foto *Unmanned Aerial Vehicle* (UAV) dataset MOPAD ke dalam lima kelas, yaitu Healthy, Small, Yellow, Grass, dan Dead. Nama kelas mengikuti label asli pada berkas anotasi, karena padanan Grass dengan kelas Mismanaged pada instruksi tugas belum dapat dibuktikan. Model yang digunakan adalah Vision Transformer ViT-B/16 yang telah dilatih sebelumnya pada ImageNet-21k (`google/vit-base-patch16-224-in21k`), lalu di-*fine-tune* menggunakan pendekatan *transfer learning*.

## Ringkasan

- Dari 2.303 foto drone yang tersedia, diperoleh 151.586 citra tajuk dengan distribusi kelas yang sangat timpang: Healthy mencakup 75,76% data, sedangkan Dead hanya 0,19% (rasio sekitar 389:1).
- Pada Eksperimen 1, model mencapai akurasi uji 0,99995 dan F1-score macro 0,99997. Namun, pemeriksaan koordinat foto menunjukkan bahwa foto validasi dan uji beririsan secara spasial dengan foto latih, sehingga hasil ini kemungkinan melebih-lebihkan kemampuan generalisasi.
- Ketika model diuji pada area kebun yang tidak pernah dilihat saat pelatihan, F1-score macro turun menjadi 0,4349 hingga 0,5299. Penurunan ini juga dipengaruhi data latih yang jauh lebih sedikit, yaitu sekitar 13 ribu *crop* dibanding 108 ribu pada Eksperimen 1. Kelas langka, terutama Dead dan Grass, menjadi hambatan utama.
- *Hyperparameter tuning* memilih *learning rate* 5 × 10⁻⁵ berdasarkan F1-score macro validasi tertinggi, yaitu 0,4170.

## Laporan dan Presentasi

- [Laporan lengkap (PDF)](docs/Laporan_UTS_AI_Kelompok3_ViT-B16_MOPAD.pdf)
- [Materi presentasi (PDF)](docs/Presentasi_UTS_AI_Kelompok3_ViT-B16_MOPAD.pdf)

## Struktur Repositori

```
klasifikasi-sawit-vit-mopad/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_Eksperimen_1_dan_2.ipynb
│   └── 02_Tuning_Learning_Rate_Eksperimen_3.ipynb
├── hasil_tuning/            Keluaran Eksperimen 3 (CSV dan PNG)
├── figures/                 Gambar hasil EDA dan evaluasi
└── docs/                    Laporan dan materi presentasi
```

Penjelasan rinci setiap folder terdapat pada berkas `README.md` di dalam folder tersebut.

## Dataset

Penelitian ini menggunakan dataset publik MOPAD (*Multi-class Oil PAlm Detection*) dari Zheng et al. (2021), yang dapat diunduh melalui repositori <https://github.com/rs-dl/MOPAD>. Data yang dipakai adalah rilis Site 2 melalui tautan Google Drive pada repositori tersebut; data Site 1 hanya tersedia melalui Baidu Wangpan sehingga tidak digunakan. Dataset tidak disertakan dalam repositori ini karena ukurannya besar.

Setiap pohon dalam anotasi COCO dipotong sesuai *bounding box*-nya menjadi satu citra tajuk berukuran asli 24 hingga 126 piksel, lalu diubah ukurannya menjadi 224 × 224 piksel.

| Kelas | Jumlah crop | Persentase |
|---|---:|---:|
| Healthy | 114.842 | 75,76% |
| Small | 34.039 | 22,46% |
| Yellow | 1.884 | 1,24% |
| Grass | 526 | 0,35% |
| Dead | 295 | 0,19% |
| **Total** | **151.586** | **100%** |

Data berasal dari tiga area kebun, yang ditandai oleh awalan nama berkas foto: `44000_16000`, `44000_4000`, dan `52000_20000`. Anotasi mencatat 295.657 pohon (262.811 pada data latih dan 32.846 pada data validasi), lebih sedikit daripada 363.877 pohon yang dilaporkan Zheng et al. (2021). Dari 3.999 foto latih yang tercatat pada anotasi, hanya 1.803 berkas yang tersedia pada rilis publik (folder `train2017` di Google Drive MOPAD memang hanya berisi 1.803 foto), sehingga penelitian ini memakai foto yang tersedia saja.

## Metodologi

Model diimplementasikan dengan `ViTForImageClassification` dari Hugging Face Transformers. *Classification head* bawaan diganti dengan lapisan linear berkeluaran lima kelas, lalu seluruh parameter model di-*fine-tune* menggunakan optimizer AdamW.

Penelitian ini terdiri atas tiga eksperimen yang terutama berbeda pada cara pembagian data.

| Eksperimen | Pembagian data | Latih / validasi / uji (*crop*) | Pemilihan model | Tujuan |
|---|---|---|---|---|
| **Eksperimen 1** | Dibagi per foto dengan StratifiedGroupKFold | 108.319 / 21.980 / 21.287 | Akurasi validasi tertinggi (epoch 2) | Membangun model awal |
| **Eksperimen 2** | Seluruh area `44000_16000` menjadi data uji; validasi sekitar 12% dari dua area lain berbasis blok 3.072 piksel, dan foto latih yang beririsan dengan validasi dikeluarkan | 13.750 / 6.899 / 44.862 | Epoch terakhir (validasi tidak dipakai) | Menguji generalisasi pada area kebun baru |
| **Eksperimen 3** | Latih dari area `52000_20000`, validasi dari area `44000_4000`, dan uji dari area `44000_16000` | 12.952 / 51.831 / 44.862 | F1-score macro validasi tertinggi | *Hyperparameter tuning* untuk *learning rate* |

Pada Eksperimen 2 dan 3, kelas Healthy dan Small pada data latih dibatasi masing-masing 6.000 citra (*undersampling*) untuk kedua run, sehingga data latihnya jauh lebih kecil daripada Eksperimen 1 dan perbandingan antareksperimen perlu dibaca dengan hati-hati. Run A (*baseline*) tidak memakai augmentasi maupun bobot kelas, sedangkan Run B menambahkan augmentasi (flip, rotasi, dan *color jitter*) serta *cross-entropy* berbobot kelas. Eksperimen 2 dilatih dengan *loop* PyTorch dan dievaluasi menggunakan bobot epoch terakhir, sedangkan Eksperimen 3 memakai `Trainer` Hugging Face dengan pemilihan *checkpoint* berdasarkan F1-score macro validasi.

| Parameter | Nilai |
|---|---|
| Checkpoint pra-latih | `google/vit-base-patch16-224-in21k` |
| Ukuran masukan | 224 × 224 piksel |
| Optimizer | AdamW; penjadwal linear pada Eksperimen 1 dan 3, *learning rate* konstan pada Eksperimen 2 |
| Learning rate | 5 × 10⁻⁵ (dipilih melalui tuning pada Eksperimen 3) |
| Batch size | 32 |
| Jumlah epoch | 3 (Eksperimen 1), 2 (Eksperimen 2 dan 3) |
| Implementasi pelatihan | `Trainer` Hugging Face (Eksperimen 1 dan 3), *loop* PyTorch dengan AMP (Eksperimen 2) |
| Seed | 42 |
| Lingkungan | Google Colab; GPU NVIDIA L4 pada Eksperimen 1 dan 3. Jenis GPU Eksperimen 2 tidak dicetak pada output pelatihan, tetapi metadata runtime notebook `01` mencatat NVIDIA T4 |

## Cara Menjalankan

1. Unduh dataset MOPAD dan simpan di Google Drive dengan struktur berikut.

   ```
   MyDrive/
   └── DKA TUGAS/
       ├── uav_palm_data/     annotations/, train2017/, val2017/
       └── tabel_pohon.csv    dibuat oleh notebook 01
   ```

2. Buka notebook di Google Colab melalui menu **File → Upload notebook**, atau gunakan tombol berikut.

   | Notebook | Buka di Colab |
   |---|---|
   | `01_Eksperimen_1_dan_2.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andialarice/klasifikasi-sawit-vit-mopad/blob/main/notebooks/01_Eksperimen_1_dan_2.ipynb) |
   | `02_Tuning_Learning_Rate_Eksperimen_3.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andialarice/klasifikasi-sawit-vit-mopad/blob/main/notebooks/02_Tuning_Learning_Rate_Eksperimen_3.ipynb) |

3. Pilih GPU melalui **Runtime → Change runtime type**. Eksperimen 1 dan 3 kelompok kami dijalankan dengan NVIDIA L4.
4. Jalankan notebook `01` terlebih dahulu karena notebook ini membuat `tabel_pohon.csv`, kemudian jalankan notebook `02`.

Seluruh pustaka yang digunakan tercantum dalam `requirements.txt` dan sudah tersedia secara bawaan di Google Colab, kecuali beberapa pustaka yang dipasang di dalam notebook.

## Hasil

### Perbandingan antareksperimen

| Eksperimen | Run | Akurasi uji | F1-score macro | F1-score weighted |
|---|---|---:|---:|---:|
| Eksperimen 1 | Baseline | 0,99995 | 0,99997 | 0,99995 |
| Eksperimen 2 | A (baseline) | 0,9370 | 0,4973 | 0,9367 |
| Eksperimen 2 | B (augmentasi + bobot kelas) | 0,9410 | 0,5299 | 0,9380 |
| Eksperimen 3 | A (baseline) | 0,9202 | 0,4349 | 0,9214 |
| Eksperimen 3 | B (augmentasi + bobot kelas) | 0,8886 | 0,4669 | 0,9113 |

Akurasi Eksperimen 2 dan 3 tetap tampak tinggi karena 86,5% pohon pada area uji adalah Healthy. Oleh karena itu, F1-score macro digunakan sebagai metrik utama karena memberi bobot yang sama pada setiap kelas.

### Hasil tuning learning rate (Eksperimen 3)

| Learning rate | F1-score macro validasi | Akurasi validasi |
|---|---:|---:|
| 1 × 10⁻⁴ | 0,4008 | 0,9457 |
| **5 × 10⁻⁵** | **0,4170** | **0,9530** |
| 2 × 10⁻⁵ | 0,3638 | 0,9525 |

![Hasil tuning learning rate](figures/tuning_learning_rate.png)

F1-score macro validasi ketiga kandidat tertinggi pada epoch pertama, lalu menurun pada epoch kedua. Pola ini mengindikasikan bahwa model mulai menyesuaikan diri secara berlebihan terhadap area latih.

### Recall per kelas pada area uji `44000_16000`

| Kelas | Eksp. 2 Run A | Eksp. 2 Run B | Eksp. 3 Run A | Eksp. 3 Run B |
|---|---:|---:|---:|---:|
| Dead | 0,0000 | 0,1863 | 0,0000 | 0,0062 |
| Grass | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| Yellow | 0,6878 | 0,7901 | 0,3149 | 0,6823 |
| Small | 0,8682 | 0,6922 | 0,8625 | 0,6951 |
| Healthy | 0,9543 | 0,9820 | 0,9391 | 0,9227 |

Gambar pendukung lainnya, seperti distribusi kelas, contoh crop, dan *confusion matrix*, tersedia di folder [`figures/`](figures/).

## Temuan Utama

1. **Akurasi tinggi dapat menyesatkan.** Pembagian data per foto belum mencegah kebocoran karena foto drone saling tumpang tindih, sehingga pohon yang sama dapat muncul pada data latih sekaligus data uji.
2. **Cara membagi data lebih menentukan hasil daripada arsitektur.** Semakin ketat pemisahan spasial antara data latih dan data uji, semakin rendah angka yang diperoleh, tetapi semakin jujur gambaran kemampuan model.
3. **Kelangkaan data adalah hambatan utama.** Augmentasi dan bobot kelas menaikkan *recall* Dead dan Yellow, tetapi juga dapat memicu prediksi berlebih. Pada Eksperimen 3 Run B, misalnya, model memprediksi Grass sebanyak 2.332 kali dan seluruhnya salah.

## Keterbatasan

- Data kelas minoritas sangat sedikit, dan kelas Grass hampir seluruhnya berasal dari satu area.
- Pemetaan label Grass ke istilah Mismanaged pada instruksi tugas belum dapat dibuktikan dari berkas anotasi, sehingga hasil dilaporkan menggunakan nama label asli.
- Tuning hanya mencakup tiga kandidat *learning rate*, dan *validation set* Eksperimen 3 tidak memuat kelas Grass.
- Ketiga eksperimen berbeda dalam jumlah data latih, jumlah epoch, dan cara pemilihan model, sehingga perbandingan antareksperimen bersifat indikatif.
- Seluruh eksperimen dijalankan dengan satu *seed* tanpa validasi silang.

## Bobot Model

Bobot model hasil pelatihan tidak disertakan dalam repositori ini karena ukurannya sekitar 327 MB, melebihi batas ukuran berkas GitHub sebesar 100 MB. Model dapat dilatih ulang dengan menjalankan notebook yang tersedia.

## Anggota Kelompok

Urutan anggota disusun berdasarkan besarnya kontribusi dalam pengerjaan kode dan laporan.

| No | Nama | NIM |
|---|---|---|
| 1 | Muh Ghazy Daffa Sampe | 2309106063 |
| 2 | Andi Muhammad Alarice Haekal | 2509106083 |
| 3 | Nuril Akmal | 2509106074 |
| 4 | Aryasatya Rakha Phanyputra | 2509106066 |
| 5 | Muhammad Ihsan Rosadi | 2509106081 |
| 6 | Ulung Priskeaji Bintang Ramadhan | 2509106051 |
| 7 | Muhammad Noval Arifinnur | 2509106079 |
| 8 | Ahmad Mujahid | 2509106059 |
| 9 | Arif Abdurrahman Siddiq | 2509106064 |
| 10 | Mahdi Sarwan Abdullah | 2509106067 |
| 11 | Zeinal Abidin | 2509106075 |
| 12 | Christian Laga Lewo Maran | 2509106058 |
| 13 | Clive Owen Surianto | 2509106053 |
| 14 | Nathanael Larry Glasia | 2509106068 |
| 15 | Muhammad Naufal Abimar | 2509106050 |
| 16 | Hammam Syamil | 2509106073 |
| 17 | Nuur Rahman Fadlilah | 2509106056 |
| 18 | Aditya Nur Atha | 2509106082 |

## Referensi

1. Zheng, J., Fu, H., Li, W., Wu, W., Yu, L., Yuan, S., et al. (2021). Growing status observation for oil palm trees using Unmanned Aerial Vehicle (UAV) images. *ISPRS Journal of Photogrammetry and Remote Sensing, 173*, 95-121. <https://doi.org/10.1016/j.isprsjprs.2021.01.008>
2. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*.
3. Thapa, A., Horanont, T., Neupane, B., Klaylee, J., & Witayangkurn, A. (2025). Classification of oil palm tree conditions from UAV imagery using the YOLO object detector. *Big Earth Data, 9*(4), 860-886. <https://doi.org/10.1080/20964471.2025.2491881>
4. Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., et al. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 38-45.
5. Repositori dataset MOPAD: <https://github.com/rs-dl/MOPAD>
