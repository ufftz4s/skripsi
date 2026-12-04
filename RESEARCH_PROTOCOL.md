# Research Protocol

**Title:** Penerapan Transfer Learning MobileNetV3‑Small dengan Efficient Channel Attention dalam Sistem Deteksi Kantuk dan Estimasi Jarak Wajah terhadap Kamera pada Penggunaan Laptop

---

## 1. Tujuan dan Ruang Lingkup Penelitian
- Mengembangkan model klasifikasi kantuk berbasis **MobileNetV3‑Small** dengan modul **Efficient Channel Attention (ECA)** untuk mendeteksi kantuk driver menggunakan citra wajah.
- Mengembangkan model regresi jarak wajah‑kamera menggunakan **MobileNetV3‑Small + ECA** pada dataset **CMDP**.
- Mengevaluasi akurasi, efisiensi (FPS, waktu inferensi), dan robustitas model pada perangkat laptop standar.
- Semua percobaan akan dilakukan pada data yang telah **diaudit** (lihat bagian 3).

---

## 2. Dataset DDD dan CMDP berdasarkan audit aktual
### 2.1 Driver Drowsiness Dataset (DDD)
- Total gambar PNG: **41 793**
- Drowsy: **22 348**
- Non‑drowsy: **19 445**
- Contoh resolusi: 227 × 227 px (semua gambar berukuran seragam).

### 2.2 Caltech Multi‑Distance Portraits (CMDP)
- Total gambar JPEG: **1 171** (dari CMDP_1 dan CMDP_2)  
- Total file anotasi `.mat`: **51** (subject‑level, belum ter‑link ke tiap gambar).  
- **Jumlah subjek unik** masih **PENDING**: publikasi awal menyebut 53 subjek, versi dataset 2.0.0 mencantumkan 51 subjek, dan parsing nama file menemukan 53 ID. Rekonsiliasi diperlukan antara ID gambar, ID anotasi, dan struktur arsip.  
- Jarak yang tersedia (feet): **2, 3, 4, 6, 8, 12, 16** – distribusi per jarak masih **PENDING** (belum diverifikasi dari manifest yang telah diperbaiki); terdapat dua gambar non‑standard `IMG_9471`, `IMG_9472`.  
- Resolusi gambar: distribusi lengkap **PENDING**; beberapa gambar beresolusi tinggi (≈ 3072 × 2048) dan beberapa beresolusi lebih rendah (≈ 960 × 1080), namun belum dihitung secara menyeluruh.  
- Setiap subjek memiliki **7 variasi jarak**; sebagian subjek memiliki **4 view‑variant** (original/raw, STANDARDIZED_MANUAL, STANDARDIZED_RCPR_300F, STANDARDIZED_RCPR_CMDP). Pilihan varian untuk pelatihan akan diputuskan setelah kualitas dan kelengkapan tiap varian diperiksa.  
- **Status verifikasi:**
  - *Parsing* gambar berhasil untuk semua JPEG kecuali dua non‑standard.
  - *Link* antara gambar dan file `.mat` belum terkonfirmasi (**PENDING**).

---

## 3. Status Audit Dataset dan Informasi yang Belum Terverifikasi
| Item | Status |
|------|--------|
| Jumlah gambar DDD | Verified |
| Jumlah gambar CMDP | Verified |
| Subjek unik CMDP | **PENDING** – rekonsiliasi antara ID gambar, ID anotasi, dan struktur arsip diperlukan |
| Jarak label parsable | Verified (7 values) |
| File `.mat` per subjek | **PENDING** – belum dipetakan ke gambar |
| Gambar tanpa anotasi | **PENDING** – semua gambar saat ini tidak memiliki anotasi ter‑link |
| Duplikasi gambar (hash) | Verified – tidak ada duplikat identik, hanya variasi view |
| Resolusi distribusi | **PENDING** – distribusi resolusi lengkap belum dihitung |

---

## 4. Preprocessing Gambar
1. **Resize** semua citra ke **224 × 224** px (input MobileNetV3).
2. **Normalisasi** pixel ke rentang **[0, 1]** menggunakan persamaan:
   $$\hat{x}=\frac{x}{255}$$
   *Implementasi:* `utils/preprocess.py` → fungsi `normalize_image`.
3. **Augmentasi** (hanya untuk training, **PLANNED**): rotasi ±10°, flip horizontal, color jitter.
4. **Konversi label jarak** dari feet ke cm (rumus di bagian 14).

---

## 5. Penanganan Duplikasi
- Tidak ada duplikasi identik (SHA‑256). 
- **Strategi:** pilih satu view per subjek‑jarak untuk eksperimen baseline; opsi **PLANNED** untuk menggunakan semua view sebagai augmentasi.
- Semua keputusan dicatat dalam log eksperimen.

---

## 6. Identifikasi `subject_id` dan Distance Label
- Regex yang dipakai untuk mengekstrak ID dan jarak:
  ```python
  pattern = r"^(?P<subject>[^_]+)_(?P<distance>\d+)\.jpg$"
  ```
- `subject_id` = grup `subject`; `distance_feet` = grup `distance` (int).
- Jika parsing gagal (mis. `IMG_9471.jpg`), label ditandai **PENDING**.
- Implementasi di `utils/id_parser.py`.

---

## 7. Strategi Pembagian Data & Pencegahan Data Leakage
- **Stratified K‑fold (K=5)** pada level **subjek**; tiap fold tidak memperbolehkan subjek yang sama muncul di train dan test.
- Setiap fold mempertahankan distribusi jarak yang sama (7 kelas).
- Pembagian dilakukan setelah **filter** duplikat/invalid dan **shuffle** dengan seed yang tercatat (**PLANNED**).

---

## 8. Arsitektur MobileNetV3‑Small
- Model standar MobileNetV3‑Small (TensorFlow/Keras) – `models/mobilenet_v3.py` → kelas `MobileNetV3Small`.
- Menggunakan **bottleneck blocks** dengan **SE (Squeeze‑Excitation)** built‑in.
- Output feature map → **Global Average Pooling** → **Dense** (classification/regression head).

---

## 9. Penjelasan SE bawaan
- SE blok menghitung **squeeze** via global avg‑pool, **excite** via dua fully‑connected layer dengan aktivasi `relu` dan `sigmoid`.
- Persamaan:
  $$s = \sigma (W_2 \;\text{ReLU}(W_1 \; z))$$
  where \(z\) is the channel‑wise descriptor, \(W_1,W_2\) are weight matrices, \(\sigma\) sigmoid.
- Implementasi di `models/blocks.py` → fungsi `se_block`.

---

## 10. Penambahan ECA dan Posisi Penempatannya
- **ECA** menggantikan SE atau ditambahkan **setelah setiap bottleneck** (parameter `eca_position` = `after_bottleneck`).
- Implementasi di `models/eca.py` → fungsi `eca_block`.
- Posisi dapat di‑konfigurasi (`pre_head`, `post_head`, `after_bottleneck`).

---

## 11. Model Klasifikasi DDD
- Head: `Dense(2, activation='softmax')`.
- Loss: **Cross Entropy** (lihat bagian 14).
- Optimizer: **Adam** (lihat bagian 14).
- Metric: **Accuracy**, **Precision**, **Recall**, **F1‑Score**.

---

## 12. Model Regresi CMDP
- Head: `Dense(1, activation='linear')`.
- Loss: **Mean Squared Error**.
- Metric: **MAE**, **RMSE**, **R²**.

---

## 13. Optimizer dan Fungsi Loss
- Optimizer: Adam (learning‑rate configurable).
- Losses:
  - `categorical_crossentropy` untuk klasifikasi.
  - `mean_squared_error` untuk regresi.
- Implementasi di `utils/optimizers.py` dan `utils/losses.py`.

---

## 14. Semua Persamaan Evaluasi
| Persamaan | Variabel | Penjelasan | Implementasi |
|----------|----------|------------|--------------|
| **Konversi feet → cm** | $f$ (feet) | $c = f \times 30.48$ | `utils/conversions.py::feet_to_cm` |
| **Normalisasi gambar** | $x$ (pixel 0‑255) | $\hat{x}=x/255$ | `utils/preprocess.py::normalize_image` |
| **Global Average Pooling** | $F_{c,h,w}$ | $g_c = \frac{1}{H W}\sum_{h,w}F_{c,h,w}$ | `models/pooling.py::global_avg_pool` |
| **Efficient Channel Attention (ECA)** | $X\in\mathbb{R}^{C\times H\times W}$ | $s = \sigma(\text{Conv1D}(\text{AvgPool}(X)))$; $Y = X\odot s$ | `models/eca.py::eca_block` |
| **Cross Entropy Loss** | $y_i$ (one‑hot), $p_i$ (pred) | $L = -\sum_i y_i \log(p_i)$ | `utils/losses.py::cross_entropy` |
| **Mean Squared Error** | $y$, $\hat{y}$ | $L = \frac{1}{N}\sum (y-\hat{y})^2$ | `utils/losses.py::mse` |
| **Adam Optimizer** | $\theta$ (params) | update rule per Kingma & Ba (2014) | `utils/optimizers.py::Adam` |
| **Accuracy** | $\hat{y}, y$ | $\text{Acc}=\frac{1}{N}\sum \mathbf{1}(\hat{y}=y)$ | `utils/metrics.py::accuracy` |
| **Precision** | TP, FP | $\frac{TP}{TP+FP}$ | `utils/metrics.py::precision` |
| **Recall** | TP, FN | $\frac{TP}{TP+FN}$ | `utils/metrics.py::recall` |
| **F1‑Score** | Prec, Rec | $2\frac{\text{Prec}\times\text{Rec}}{\text{Prec}+\text{Rec}}$ | `utils/metrics.py::f1_score` |
| **MAE** | $|y-\hat{y}|$ | $\frac{1}{N}\sum |y-\hat{y}|$ | `utils/metrics.py::mae` |
| **RMSE** | MSE | $\sqrt{\text{MSE}}$ | `utils/metrics.py::rmse` |
| **R²** | $SS_{res}, SS_{tot}$ | $1-\frac{SS_{res}}{SS_{tot}}$ | `utils/metrics.py::r2_score` |
| **FPS** | $T$ (inference time per frame) | $\text{FPS}=\frac{1}{T}$ | `utils/perf.py::compute_fps` |
| **Rata‑rata waktu inferensi** | $T_i$ | $\bar{T}=\frac{1}{N}\sum T_i$ | `utils/perf.py::avg_inference_time` |

---

## 15. Eksperimen Perbandingan Baseline dan ECA
- **Eksperimen 1:** MobileNetV3‑Small (SE) – baseline.
- **Eksperimen 2:** MobileNetV3‑Small + ECA (posisi `after_bottleneck`).
- Kedua eksperimen akan dijalankan pada **DDD** (klasifikasi) dan **CMDP** (regresi).
- Semua konfigurasi (seed, batch size, LR) dicatat dalam **EXPERIMENT_LOG.csv**.
- Status: **PLANNED**.

---

## 16. Pengukuran Efisiensi
- Mengukur **FPS** dan **rata‑rata waktu inferensi** pada laptop dengan CPU Intel i7‑7700HQ, RAM 16 GB.
- Pengujian dilakukan dengan batch size = 1 (real‑time).
- Catatan: hasil akan di‑isi setelah percobaan (**PLANNED**).

---

## 17. Integrasi Sistem Webcam
1. Menggunakan OpenCV untuk capture frame (`cv2.VideoCapture(0)`).
2. Preprocess → model inference → post‑process (label display).
3. Sistem menampilkan **indikator kantuk** (red/green) dan **estimasi jarak** (cm) secara real‑time.
4. Kode utama di `src/webcam_system.py`.

---

## 18. Pengujian Sistem
- **Uji fungsi**: akurasi deteksi kantuk pada 20 subjek (tidak termasuk dalam training set).
- **Uji jarak**: error absolut (MAE) pada kamera‑laptop setup standar.
- **Uji kinerja**: FPS > 15 untuk real‑time.
- Semua hasil akan di‑isi pada **EXPERIMENT_LOG.csv** setelah percobaan (**PLANNED**).

---

## 19. Keterbatasan Penelitian
- Dataset CMDP memiliki **view‑variant** yang dapat mempengaruhi generalisasi.
- Anotasi `.mat` belum ter‑link ke gambar (pending), sehingga tidak dapat digunakan untuk supervised landmark training.
- Pengujian hanya pada satu jenis laptop; hasil mungkin tidak langsung dapat digeneralisasi ke perangkat lain.
- Model belum di‑optimalkan untuk **edge device** (GPU bukan dipertimbangkan).

---

*Dokumen ini akan diperbarui seiring dengan progres eksperimen dan verifikasi data.*