# Hasil Tuning (Eksperimen 3)

Folder ini berisi keluaran notebook [`02_Tuning_Learning_Rate_Eksperimen_3.ipynb`](../notebooks/02_Tuning_Learning_Rate_Eksperimen_3.ipynb). Seluruh berkas dihasilkan langsung oleh notebook tanpa penyuntingan manual.

| Berkas | Isi |
|---|---|
| `distribusi_data.csv` | Jumlah citra tajuk per kelas pada data latih, validasi, dan uji |
| `hasil_tuning_lr.csv` | Hasil validasi untuk setiap kandidat *learning rate* |
| `grafik_tuning_lr.png` | Grafik F1-score macro validasi per epoch untuk setiap *learning rate* |
| `metrik_global_uji.csv` | Akurasi, *precision* macro, *recall* macro, F1-score macro, dan F1-score weighted Run A dan Run B pada data uji |
| `metrik_per_kelas_uji.csv` | *Precision*, *recall*, dan F1-score setiap kelas pada data uji |
| `confusion_matrix_run_a.png` | *Confusion matrix* Run A pada data uji |
| `confusion_matrix_run_b.png` | *Confusion matrix* Run B pada data uji |

## Distribusi Data

| Kelas | Latih (`52000_20000`) | Validasi (`44000_4000`) |
|---|---:|---:|
| Dead | 39 | 95 |
| Grass | 469 | 0 |
| Healthy | 6.000 | 47.444 |
| Small | 6.000 | 3.214 |
| Yellow | 444 | 1.078 |
| **Total** | **12.952** | **51.831** |

Data uji berasal dari area `44000_16000` dengan total 44.862 citra tajuk. Kelas Healthy dan Small pada data latih dibatasi masing-masing 6.000 citra.

## Ringkasan Hasil

**Tuning learning rate**

| Learning rate | F1-score macro validasi | Akurasi validasi | Lama pelatihan (detik) |
|---|---:|---:|---:|
| 1 × 10⁻⁴ | 0,4008 | 0,9457 | 271,2 |
| **5 × 10⁻⁵** | **0,4170** | **0,9530** | **274,0** |
| 2 × 10⁻⁵ | 0,3638 | 0,9525 | 274,2 |

**Evaluasi pada data uji dengan learning rate 5 × 10⁻⁵**

| Run | Akurasi | Precision macro | Recall macro | F1-score macro | F1-score weighted |
|---|---:|---:|---:|---:|---:|
| A (*baseline*) | 0,9202 | 0,5241 | 0,4233 | 0,4349 | 0,9214 |
| B (augmentasi + bobot kelas) | 0,8886 | 0,6691 | 0,4613 | 0,4669 | 0,9113 |

Run B menaikkan F1-score macro, tetapi akurasinya turun karena model memprediksi kelas Grass sebanyak 2.332 kali dan seluruh prediksi tersebut salah. Prediksi tersebut berasal dari 1.290 pohon Healthy, 1.019 pohon Small, dan 23 pohon Yellow. Bobot kelas yang digunakan pada Run B adalah 66,42 (Dead), 5,52 (Grass), 0,43 (Healthy), 0,43 (Small), dan 5,83 (Yellow).
