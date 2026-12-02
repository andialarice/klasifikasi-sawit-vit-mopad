# Notebooks

Folder ini berisi dua notebook Google Colab yang digunakan dalam penelitian. Kedua notebook dijalankan secara berurutan karena notebook kedua memerlukan tabel data yang dibuat oleh notebook pertama.

| Urutan | Berkas | Cakupan |
|---|---|---|
| 1 | `01_Eksperimen_1_dan_2.ipynb` | Pemahaman data, pemeriksaan integritas, EDA, *crop* RoI, Eksperimen 1, dan Eksperimen 2 |
| 2 | `02_Tuning_Learning_Rate_Eksperimen_3.ipynb` | Eksperimen 3, yaitu *tuning learning rate* serta evaluasi Run A dan Run B |

## 01_Eksperimen_1_dan_2.ipynb

Notebook ini terbagi menjadi delapan bagian.

| Bagian | Isi |
|---|---|
| 1. Akuisisi dan Pemahaman Data | Membaca anotasi COCO, memeriksa *bounding box*, dan mencocokkan anotasi dengan berkas foto yang tersedia |
| 2. Tabel Pohon dan Pembagian Data Eksperimen 1 | Membuat `tabel_pohon.csv`, lalu membagi data per foto dengan StratifiedGroupKFold tujuh lipatan |
| 3. Analisis Data Eksploratif | Distribusi kelas, distribusi kelas per area, dan contoh *crop* untuk setiap kelas |
| 4. Crop RoI | Memotong setiap pohon sesuai *bounding box*-nya ke folder `{bagian}/{kelas}` |
| 5. Instalasi Pustaka | Memasang pustaka Hugging Face yang diperlukan |
| 6. Eksperimen 1: *Fine-Tuning* | Melatih ViT-B/16 dengan `Trainer` Hugging Face selama tiga epoch |
| 7. Eksperimen 1: Evaluasi dan Pemeriksaan Kebocoran | Mengevaluasi *checkpoint* epoch 2 pada *test set* dan memeriksa irisan spasial antara foto latih, validasi, dan uji |
| 8. Eksperimen 2 | Pembagian *leave-one-area-out* dengan *spatial purging*, pelatihan Run A dan Run B, serta evaluasi pada area `44000_16000` |

**Rincian Eksperimen 2.** Seluruh area `44000_16000` dijadikan data uji. Data validasi diambil sekitar 12% dari dua area lainnya dengan StratifiedGroupKFold berbasis blok koordinat 3.072 piksel, dan foto latih yang beririsan dengan foto validasi dikeluarkan. Kelas Healthy dan Small pada data latih dibatasi masing-masing 6.000 citra. Model dilatih dua epoch dengan *loop* PyTorch, *mixed precision* (AMP), dan *learning rate* konstan 5 × 10⁻⁵. Model dari epoch terakhir langsung dievaluasi pada data uji, sehingga data validasi tidak dipakai untuk memilih model.

**Masukan**

- Folder `uav_palm_data/` berisi anotasi dan foto MOPAD di Google Drive.

**Keluaran**

- `tabel_pohon.csv` dan `tabel_pohon_split.csv`, yaitu daftar seluruh citra tajuk beserta kelas, area, foto asal, dan pembagian data Eksperimen 1.
- Citra tajuk hasil *crop* dan bobot model hasil pelatihan. Keduanya tidak diunggah ke repositori ini karena ukurannya besar.
- Grafik EDA, log pelatihan per epoch, *classification report*, dan *confusion matrix* yang tersimpan sebagai output sel.

## 02_Tuning_Learning_Rate_Eksperimen_3.ipynb

Notebook ini menguji pengaruh *learning rate* terhadap kinerja model dengan pembagian data per area.

**Tahapan utama**

1. Membaca `tabel_pohon.csv` dan membagi data per area. Area `52000_20000` digunakan sebagai data latih, area `44000_4000` sebagai data validasi, dan area `44000_16000` sebagai data uji.
2. Membatasi kelas Healthy dan Small pada data latih masing-masing 6.000 citra.
3. Melatih model dengan tiga kandidat *learning rate*, yaitu 1 × 10⁻⁴, 5 × 10⁻⁵, dan 2 × 10⁻⁵, masing-masing selama dua epoch dengan `Trainer` Hugging Face.
4. Memilih *learning rate* dengan F1-score macro validasi tertinggi.
5. Melatih ulang model dengan *learning rate* terpilih dalam dua konfigurasi, yaitu Run A (*baseline*) dan Run B (augmentasi serta *cross-entropy* berbobot kelas), lalu mengevaluasinya pada data uji.

**Masukan**

- `tabel_pohon.csv` dari notebook `01`.
- Folder `uav_palm_data/` untuk membaca ulang foto asli.

**Keluaran**

- Tujuh berkas hasil yang disimpan ke folder `hasil_tuning/`. Penjelasan tiap berkas terdapat pada [`../hasil_tuning/README.md`](../hasil_tuning/README.md).

**Catatan.** Notebook ini menetapkan ukuran blok koordinat sebesar 4.096 piksel. Ukuran tersebut lebih besar daripada rentang koordinat tiap area, sehingga setiap area menjadi satu kelompok utuh dan pembagian data otomatis menjadi per area. Akibatnya, data validasi tidak memuat kelas Grass. Hasil tetap dilaporkan apa adanya dan keterbatasan ini dibahas dalam laporan.

## Lingkungan Eksekusi

Kedua notebook dijalankan di Google Colab. Eksperimen 1 dan Eksperimen 3 menggunakan GPU NVIDIA L4. Jenis GPU tidak dicetak pada output pelatihan Eksperimen 2, tetapi metadata runtime notebook `01` mencatat NVIDIA T4. Versi pustaka yang tercatat pada keluaran notebook adalah Python 3.13, PyTorch 2.14.1, dan Transformers 5.22.1. Satu sesi pelatihan untuk setiap kandidat *learning rate* pada notebook `02` memerlukan waktu sekitar 271 hingga 274 detik. Sebelum menjalankan notebook, sesuaikan alamat folder Google Drive pada sel konfigurasi awal dengan lokasi dataset masing-masing.
