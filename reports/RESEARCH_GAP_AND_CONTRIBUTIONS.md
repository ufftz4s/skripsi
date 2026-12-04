# Research Gap, Kontribusi, Tinjauan Pustaka, dan Rancangan Validasi

**Judul Penelitian:**
*Penerapan Transfer Learning MobileNetV3-Small dengan Efficient Channel Attention dalam Sistem Deteksi Kantuk dan Estimasi Jarak Wajah terhadap Kamera pada Penggunaan Laptop*

---

## 1. Status dan Ruang Lingkup Penelitian

Setiap pernyataan dalam dokumen ini menggunakan satu sistem label status yang konsisten:

| Label Status | Pengertian |
|---|---|
| `[FAKTA TERVERIFIKASI]` | Diverifikasi langsung dari file dataset, manifest, laporan audit, environment `.venv`, atau metadata/abstrak publikasi terindeks. |
| `[EKSPERIMEN SELESAI]` | Tahap pemrosesan/validasi yang sudah dieksekusi dan menghasilkan artefak terverifikasi (saat ini baru mencakup pembangkitan dan verifikasi split 5-fold DDD; **pelatihan model belum dijalankan**). |
| `[RANCANGAN BELUM DIJALANKAN]` | Protokol atau pipeline yang telah dirancang tetapi belum dieksekusi (split 5-fold CMDP, pelatihan V0–V2, benchmark efisiensi, dan uji integrasi). |
| `[HIPOTESIS]` | Dugaan ilmiah yang masih harus dibuktikan secara empiris. |
| `[KLAIM BELUM BISA DIBUAT]` | Klaim yang belum memiliki bukti empiris atau berada di luar cakupan data sehingga belum boleh dinyatakan. |

**Ruang Lingkup (`[FAKTA TERVERIFIKASI]`):**
- Penelitian menggunakan **dua model independen** (bukan *joint multi-task*): (1) klasifikasi biner deteksi kantuk pada DDD, dan (2) regresi estimasi jarak wajah terhadap kamera pada CMDP Original/RAW.
- Kedua model diuji dengan tiga varian arsitektur (**V0, V1, V2**) berbasis `MobileNetV3-Small`, dengan modul *Squeeze-and-Excitation* (SE) bawaan **tetap dipertahankan** pada seluruh varian.

---

## 2. Tinjauan Penelitian Terdahulu

`[FAKTA TERVERIFIKASI]` Penggunaan *channel attention* (termasuk ECA) maupun MobileNetV3 untuk deteksi kantuk pengemudi sudah banyak dipublikasikan, sehingga **penggunaan ECA untuk deteksi kantuk bukan merupakan hal baru**. Empat publikasi relevan (2024–2026) dibandingkan pada tabel berikut (*catatan: informasi dari keempat publikasi diperoleh melalui abstrak dan metadata terindeks, bukan penelaahan full-text*):

| Studi & DOI | Sumber Pemeriksaan | Metode & Backbone | Attention | Dataset & Tugas | Evaluasi & Hasil | Keterbatasan & Perbedaan dengan Penelitian Ini |
|---|---|---|---|---|---|---|
| **Debsi et al. (2024)**<br>*IET ITS*, 18(10), 1910–1930.<br>DOI: [10.1049/itr2.12560](https://doi.org/10.1049/itr2.12560) | Abstrak & metadata terindeks (bukan *full-text*) | ME-YOLOv8 (deteksi objek multi-kelas berbasis YOLOv8) | MHSA + ECA pada backbone | Dataset kustom 3.660 gambar (perilaku mengemudi multi-kelas) | mAP 97,98% | Menggunakan detektor objek YOLOv8, bukan klasifikasi MobileNetV3-Small; tidak menguji interaksi ECA tambahan di atas SE bawaan; tidak melakukan regresi jarak wajah. |
| **Fu et al. (2025)**<br>*IEEE ISSCS 2025*.<br>DOI: [10.1109/ISSCS66034.2025.11105647](https://doi.org/10.1109/ISSCS66034.2025.11105647) | Abstrak & metadata terindeks (bukan *full-text*) | MobileNetV3-FPN (klasifikasi fitur multi-skala) | SE bawaan MobileNetV3 | Drowsiness-Prediction-Dataset & NTHU-DDD (klasifikasi kantuk pengemudi) | Akurasi 97,15% & 99,40% | Menambahkan FPN pada MobileNetV3, bukan ablasi posisi ECA tambahan; tidak mencakup estimasi jarak wajah–kamera. |
| **Hassan et al. (2026)**<br>*IEEE Access*, Vol. 14.<br>DOI: [10.1109/ACCESS.2026.3658594](https://doi.org/10.1109/ACCESS.2026.3658594) | Abstrak & metadata terindeks (bukan *full-text*) | CNN kustom + 6 backbone *transfer learning* | SE, Spatial Attention, ECA, dan CBAM (diuji terpisah pada CNN kustom) | NTHU-DDD2 (klasifikasi kantuk pengemudi) | CBAM: akurasi 99,63%, AUC 0,9999 | Modul atensi dibandingkan terpisah pada CNN kustom; tidak menguji penempatan ECA tambahan di atas SE bawaan MobileNetV3-Small dan tidak mencakup regresi jarak wajah. |
| **Vimala et al. (2026)**<br>*Franklin Open*, Vol. 15, 100547.<br>DOI: [10.1016/j.fraope.2026.100547](https://doi.org/10.1016/j.fraope.2026.100547) | Abstrak & metadata terindeks (bukan *full-text*) | Membandingkan MobileNetV3-Small dan model ringan lainnya | Arsitektur standar (tanpa ablasi posisi ECA) | Yawn Eye Dataset (7.250 gambar, 4 kelas) | MobileNetV3-Small: akurasi 94,69% | Tidak melakukan ablasi posisi ECA (V1 vs V2), tidak mengevaluasi skenario *subject-independent* DDD/CMDP, dan tidak melakukan regresi jarak wajah. |

---

## 3. Research Gap dan Pertanyaan Penelitian

### 3.1 Celah Penelitian
1. **Ablasi Terkontrol Posisi ECA Tambahan di Atas SE Bawaan (`[HIPOTESIS]`):**
   **Dalam cakupan literatur yang ditinjau**, belum ditemukan pengujian terkontrol yang membandingkan penambahan ECA pada dua posisi fitur tingkat akhir MobileNetV3-Small — setelah `features[12]` sebelum GAP (V1) dan setelah `features[11]` sebelum `features[12]` (V2) — dengan tetap mempertahankan modul SE bawaan terhadap akurasi/error dan biaya komputasi.
2. **Evaluasi *Subject-Independent* dan Pencegahan *Data Leakage* (`[FAKTA TERVERIFIKASI]`):**
   Pembagian data secara acak pada dataset *frame-level* (DDD) atau pencampuran varian dari pengamatan yang sama (CMDP) berisiko membocorkan identitas subjek ke partisi uji.
3. **Pemantauan Ganda Independen untuk Pengguna Laptop (`[RANCANGAN BELUM DIJALANKAN]`):**
   Pemantauan ergonomi pengguna laptop membutuhkan sinyal kantuk dan estimasi jarak wajah–kamera secara terpisah namun terintegrasi pada level sistem, disertai analisis *domain shift* dari citra pengemudi/DSLR ke webcam laptop.

### 3.2 Pertanyaan Penelitian
1. Apakah penambahan ECA pada posisi **V1** atau **V2** di atas SE bawaan MobileNetV3-Small memberikan peningkatan kinerja yang konsisten dibandingkan **V0** pada klasifikasi kantuk DDD dan regresi jarak CMDP?
2. Bagaimana *trade-off* performa tugas (Accuracy/F1/ROC-AUC pada DDD; MAE/RMSE/$R^2$ pada CMDP) terhadap jumlah parameter, FLOPs, *latency*, dan FPS pada setiap posisi ECA?
3. Apa batasan generalisasi model DDD dan CMDP ketika dianalisis terhadap *domain shift* ke skenario webcam pengguna laptop?

---

## 4. Kontribusi Penelitian

Penelitian ini **tidak** mengklaim penggabungan `MobileNetV3-Small + ECA` sebagai *novelty* algoritmik baru dan **tidak** menyatakan kontribusi yang belum diuji sebagai hasil:

| Jenis Kontribusi | Deskripsi | Status |
|---|---|---|
| **Novelty Algoritmik** | **Tidak diklaim.** MobileNetV3-Small (Howard et al., 2019) dan ECA (Wang et al., 2020) merupakan komponen yang sudah ada di literatur. | `[KLAIM BELUM BISA DIBUAT]` |
| **Kontribusi Empiris** | Ablasi terkontrol posisi ECA tambahan di atas SE bawaan (V0 vs V1 vs V2) dengan protokol identik, serta pemetaan perbedaan kinerja dan biaya komputasi (parameter, FLOPs, *latency*, FPS `batch_size=1`). | `[RANCANGAN BELUM DIJALANKAN]` / `[HIPOTESIS]` |
| **Kontribusi Metodologis** | (a) Audit integritas CMDP yang mengisolasi 357 citra Original/RAW dari varian terstandardisasi; (b) evaluasi *subject-independent*: 5-Fold `StratifiedGroupKFold` berbasis `pseudo_subject_id` pada DDD (sudah dibuat) dan rancangan 5-Fold `GroupKFold` berbasis `subject_id` pada CMDP, serta rancangan *subject-level bootstrap* OOF. | `[EKSPERIMEN SELESAI]` (split DDD) & `[RANCANGAN BELUM DIJALANKAN]` (split CMDP & evaluasi) |
| **Kontribusi Implementasi** | Integrasi dua model independen (deteksi kantuk DDD + estimasi jarak wajah CMDP) ke dalam prototipe sistem pemantauan pengguna laptop disertai analisis *domain shift*. | `[RANCANGAN BELUM DIJALANKAN]` |

---

## 5. Arsitektur V0, V1, V2 dan Ablation Study

### 5.1 Struktur Aktual TorchVision `MobileNetV3-Small`
`[FAKTA TERVERIFIKASI]` Hasil pemeriksaan langsung pada `.venv` (`torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`) dengan input `(B, 3, 224, 224)`:

| Indeks Modul | Tipe Modul (`torchvision`) | Dimensi Input | Dimensi Output | SE Bawaan | Peran / Titik Ablasi |
|---|---|---|---|---|---|
| `features[0]` | `Conv2dNormActivation` (stem) | `(B, 3, 224, 224)` | `(B, 16, 112, 112)` | — | Stem convolution |
| `features[1]` | `InvertedResidual` | `(B, 16, 112, 112)` | `(B, 16, 56, 56)` | Ya | Blok bottleneck 1 |
| `features[2]` | `InvertedResidual` | `(B, 16, 56, 56)` | `(B, 24, 28, 28)` | Tidak | Blok bottleneck 2 |
| `features[3]` | `InvertedResidual` | `(B, 24, 28, 28)` | `(B, 24, 28, 28)` | Tidak | Blok bottleneck 3 |
| `features[4]` | `InvertedResidual` | `(B, 24, 28, 28)` | `(B, 40, 14, 14)` | Ya | Blok bottleneck 4 |
| `features[5]` | `InvertedResidual` | `(B, 40, 14, 14)` | `(B, 40, 14, 14)` | Ya | Blok bottleneck 5 |
| `features[6]` | `InvertedResidual` | `(B, 40, 14, 14)` | `(B, 40, 14, 14)` | Ya | Blok bottleneck 6 |
| `features[7]` | `InvertedResidual` | `(B, 40, 14, 14)` | `(B, 48, 14, 14)` | Ya | Blok bottleneck 7 |
| `features[8]` | `InvertedResidual` | `(B, 48, 14, 14)` | `(B, 48, 14, 14)` | Ya | Blok bottleneck 8 |
| `features[9]` | `InvertedResidual` | `(B, 48, 14, 14)` | `(B, 96, 7, 7)` | Ya | Blok bottleneck 9 |
| `features[10]` | `InvertedResidual` | `(B, 96, 7, 7)` | `(B, 96, 7, 7)` | Ya | Blok bottleneck 10 |
| `features[11]` | `InvertedResidual` (bottleneck 11 / terakhir) | `(B, 96, 7, 7)` | `(B, 96, 7, 7)` | Ya (`576→144→576`) | **Titik pemasangan V2 (tepat setelah `features[11]`, sebelum `features[12]`)** |
| `features[12]` | `Conv2dNormActivation` (final `1×1` conv) | `(B, 96, 7, 7)` | `(B, 576, 7, 7)` | — | **Titik pemasangan V1 (tepat setelah `features[12]`, sebelum `avgpool`)** |
| `avgpool` | `AdaptiveAvgPool2d(output_size=1)` | `(B, 576, 7, 7)` | `(B, 576, 1, 1)` | — | Global Average Pooling (GAP) sebelum `classifier` |

### 5.2 Matriks Tiga Varian Arsitektur (V0, V1, V2)
Seluruh varian mempertahankan SE bawaan di dalam `InvertedResidual`. Ukuran kernel adaptif `Conv1D` pada ECA dihitung dengan:
$$k = \psi(C) = \left|\frac{\log_2(C) + b}{\gamma}\right|_{\text{odd}}, \quad \gamma = 2, \; b = 1$$

| Varian | Deskripsi Arsitektur | Posisi ECA | Dimensi Tensor | Channel ($C$) & Kernel ($k$) | Hipotesis `[HIPOTESIS]` |
|---|---|---|---|---|---|
| **V0** | MobileNetV3-Small baseline dengan SE bawaan | Tidak ada | — | — | Acuan dasar akurasi/error, parameter, FLOPs, *latency*, dan FPS. |
| **V1** | MobileNetV3-Small (SE dipertahankan) + ECA tambahan | Setelah `features[12]`, sebelum `avgpool` (GAP) | `(B, 576, 7, 7)` | $C = 576$, $k = 5$ | Kalibrasi channel fitur akhir sebelum GAP meningkatkan representasi semantik dengan overhead komputasi minimal. |
| **V2** | MobileNetV3-Small (SE dipertahankan) + ECA tambahan | Setelah `features[11]`, sebelum `features[12]` | `(B, 96, 7, 7)` | $C = 96$, $k = 3$ | Kalibrasi channel output bottleneck terakhir sebelum konvolusi `1×1` akhir memberi efek berbeda terhadap fitur akhir dan efisiensi dibandingkan V1. |

---

## 6. Audit Dataset DDD dan CMDP

### 6.1 Audit DDD (*Driver Drowsiness Dataset*)
`[FAKTA TERVERIFIKASI]` & `[EKSPERIMEN SELESAI]` (split 5-fold):
- **Total data:** **41.793 gambar PNG** (`227×227` px) — **22.348 *Drowsy*** dan **19.445 *Non-Drowsy***.
- **Identitas kelompok (`pseudo_subject_id`):** Direkonstruksi **28 `pseudo_subject_id`** dari *prefix* nama file (tidak ada filename yang gagal mengikuti pola). Ini merupakan `pseudo_subject_id` berbasis pola nama file, **bukan `subject_id` resmi bawaan dataset**.
- **Komposisi kelas per grup:** **26 grup** memiliki kedua kelas (*Drowsy* dan *Non-Drowsy*), sedangkan grup **`F`** dan **`T`** hanya memiliki kelas *Drowsy*.
- **5-Fold `StratifiedGroupKFold`:** Sudah dibuat dan diuji pada [ddd_fold_assignments.csv](file:///D:/JOSEP/PROPOSAL%20SKIPSI/reports/ddd_fold_assignments.csv) dan [ddd_fold_summary.csv](file:///D:/JOSEP/PROPOSAL%20SKIPSI/reports/ddd_fold_summary.csv). Seluruh 41.793 gambar mendapat fold, semua fold uji memiliki kedua kelas, dan **`subject_overlap = 0`** di setiap fold:

| Fold | Train Subjects | Test Subjects | Train Images | Test Images | Drowsy (Test) | Non-Drowsy (Test) | Subject Overlap |
|---|---|---|---|---|---|---|---|
| 1 | 23 | 5 | 32.966 | 8.827 | 4.426 | 4.401 | 0 |
| 2 | 23 | 5 | 33.360 | 8.433 | 4.741 | 3.692 | 0 |
| 3 | 21 | 7 | 33.615 | 8.178 | 4.147 | 4.031 | 0 |
| 4 | 21 | 7 | 32.936 | 8.857 | 4.837 | 4.020 | 0 |
| 5 | 24 | 4 | 34.295 | 7.498 | 4.197 | 3.301 | 0 |

### 6.2 Audit CMDP (*Caltech Multi-Distance Portraits*)
`[FAKTA TERVERIFIKASI]` & `[RANCANGAN BELUM DIJALANKAN]` (fold belum dibuat):
- **Dataset utama terpilih:** **357 gambar Original/RAW** (dari 1.171 JPEG arsip, setelah mengecualikan 2 citra non-potret `IMG_9471.jpg` dan `IMG_9472.jpg`, serta tidak menghitung 55 file non-JPEG `.mat`/`.txt`).
- **Isolasi varian *standardized*:** Varian `STANDARDIZED_MANUAL`, `STANDARDIZED_RCPR_300F`, dan `STANDARDIZED_RCPR_CMDP` **tidak dicampurkan** dengan eksperimen RAW.
- **Status fold CMDP:** 5-Fold `GroupKFold` berbasis `subject_id` **belum dibuat** dan masih berstatus rancangan.

| Atribut Audit CMDP (Original/RAW) | Hasil Terverifikasi ([cmdp_final_training_manifest_original.csv](file:///D:/JOSEP/PROPOSAL%20SKIPSI/reports/cmdp_final_training_manifest_original.csv)) |
|---|---|
| Total gambar valid | **357** (`Unlabeled = 0`) |
| Total subjek unik | **51** `subject_id` |
| Tingkat jarak (feet) | **7 kategori** (`2, 3, 4, 6, 8, 12, 16` feet), masing-masing **51 gambar** |
| Distribusi resolusi | `3072×2048` (182), `2048×3072` (119), `2056×3088` (56) |
| Integritas arsip ZIP & manifest | Seluruh **357 path** ditemukan di ZIP; 0 path hilang, 0 arsip bermasalah, 0 duplikasi path/SHA-256 |
| Status 5-Fold `GroupKFold` | **Belum dibuat** (`[RANCANGAN BELUM DIJALANKAN]`) |

---

## 7. Protokol Validasi dan Eksperimen

`[RANCANGAN BELUM DIJALANKAN]` (kecuali pembagian 5-fold DDD yang berstatus `[EKSPERIMEN SELESAI]`):

1. **Skema Validasi:**
   - **DDD:** 5-Fold `StratifiedGroupKFold` berbasis `pseudo_subject_id` (sudah tersedia).
   - **CMDP:** 5-Fold `GroupKFold` berbasis `subject_id` (akan dibuat sebelum pelatihan CMDP).
2. **Isolasi Partisi (*Anti-Leakage*):**
   - Training dan validation di dalam setiap fold dipisahkan **berdasarkan subjek/`pseudo_subject_id`** (*inner group split*).
   - **Test fold dilarang** digunakan untuk memilih epoch terbaik (*early stopping*), *tuning hyperparameter*, maupun memilih arsitektur terbaik.
3. **Metrik dan Pelaporan Statistik:**
   - **Metrik DDD:** Accuracy, Precision, Recall, Macro F1-Score, ROC-AUC.
   - **Metrik CMDP:** MAE (cm & feet), RMSE (cm & feet), $R^2$, serta error per jarak.
   - **Metrik Efisiensi:** Parameter, FLOPs, ukuran model (MB), *latency* (ms/frame), dan FPS (`batch_size=1`).
   - Seluruh metrik dilaporkan **per fold** serta **mean ± SD** dari 5 fold.
   - Lima skor fold ($N = 5$) **tidak** dijadikan dasar klaim uji signifikansi statistik yang kuat karena ukuran sampel kecil dan dependensi data latih antar-fold. Penelitian merancang ***subject-level bootstrap*** pada prediksi *out-of-fold* (OOF) sebagai analisis ketidakpastian antar-varian.

---

## 8. Domain Shift dan Keterbatasan

`[FAKTA TERVERIFIKASI]` & `[KLAIM BELUM BISA DIBUAT]`

1. ***Domain Shift* DDD ke Pengguna Laptop:**
   - DDD berisi wajah pengemudi hasil *crop* `227×227` px (Viola-Jones) dengan sudut kamera kabin/dashboard dan pencahayaan berkendara, sedangkan pengguna laptop direkam webcam bezel atas layar dengan pencahayaan *indoor*/*screen glare* serta postur menunduk saat mengetik atau membaca.
   - **Batas klaim:** Validasi 5-fold DDD **hanya membuktikan generalisasi antar-`pseudo_subject_id` dalam domain DDD**, dan **tidak** otomatis membuktikan generalisasi untuk pengguna laptop tanpa validasi target-domain.
2. **Keterbatasan CMDP:**
   - Rentang jarak CMDP adalah **2–16 feet (`60,96–487,68` cm)**. Model **belum memiliki sampel training di bawah `60,96` cm**, sehingga prediksi di bawah batas tersebut merupakan ekstrapolasi dan dilarang diklaim valid.
   - Citra CMDP diambil menggunakan kamera **Canon DSLR** (`3072×2048`, `2048×3072`, `2056×3088`), **bukan** webcam laptop.

---

## 9. Daftar Referensi

Setiap referensi tercantum tepat satu kali dengan keterangan sumber pemeriksaan:

1. **Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., & Adam, H. (2019).** *Searching for MobileNetV3*. IEEE/CVF ICCV, pp. 1314–1324. DOI: [10.1109/ICCV.2019.00140](https://doi.org/10.1109/ICCV.2019.00140) *(Diperiksa melalui metadata/abstrak publikasi)*
2. **Hu, J., Shen, L., Albanie, S., Sun, G., & Wu, E. (2018).** *Squeeze-and-Excitation Networks*. IEEE/CVF CVPR, pp. 7132–7141. DOI: [10.1109/CVPR.2018.00745](https://doi.org/10.1109/CVPR.2018.00745) *(Diperiksa melalui metadata/abstrak publikasi)*
3. **Wang, Q., Wu, B., Zhu, P., Li, P., Zuo, W., & Hu, Q. (2020).** *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks*. IEEE/CVF CVPR. DOI: [10.1109/CVPR42600.2020.01155](https://doi.org/10.1109/CVPR42600.2020.01155) *(Diperiksa melalui metadata/abstrak publikasi)*
4. **Burgos-Artizzu, X. P., Ronchi, M. R., & Perona, P. (2014).** *Distance Estimation of an Unknown Person from a Portrait*. ECCV 2014. DOI: [10.1007/978-3-319-10590-1_21](https://doi.org/10.1007/978-3-319-10590-1_21) *(Diperiksa melalui metadata/abstrak publikasi)*
5. **Burgos-Artizzu, X., Ronchi, M. R., & Perona, P. (2022).** *Caltech Multi-Distance Portraits (CMDP) [Data set]*. CaltechDATA. DOI: [10.22002/D1.20110](https://doi.org/10.22002/D1.20110) | URL: [https://data.caltech.edu/records/n5vnm-mqr05](https://data.caltech.edu/records/n5vnm-mqr05) *(Dataset & manifest diaudit langsung di workspace)*
6. **Nasri, I.** *Driver Drowsiness Dataset (DDD)*. Kaggle. URL: [https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd) | Publikasi terkait DOI: [10.1007/978-981-33-6893-4_6](https://doi.org/10.1007/978-981-33-6893-4_6) *(Dataset diaudit langsung di workspace; publikasi terkait via metadata)*
7. **Debsi, A., Ling, G., Al-Mahbashi, M., Al-Soswa, M., & Abdullah, A. (2024).** *Driver distraction and fatigue detection in images using ME-YOLOv8 algorithm*. *IET Intelligent Transport Systems*, 18(10), 1910–1930. DOI: [10.1049/itr2.12560](https://doi.org/10.1049/itr2.12560) *(Diperiksa melalui abstrak & metadata terindeks, bukan full-text)*
8. **Fu, G., Fang, W., Liu, J.-R., & Nikan, S. (2025).** *A Lightweight MobileNetV3-FPN Framework for Driver Drowsiness Detection*. IEEE ISSCS 2025. DOI: [10.1109/ISSCS66034.2025.11105647](https://doi.org/10.1109/ISSCS66034.2025.11105647) *(Diperiksa melalui abstrak & metadata terindeks, bukan full-text)*
9. **Hassan, O. F., Ibrahim, A. F., Gomaa, A., Alshathri, S., El-Shafai, W., Makhlouf, M. A., & Hafiz, B. (2026).** *Comprehensive Benchmarking of Attention Enhanced CNNs and Transfer Learning Models for Real Time Driver Drowsiness Detection*. *IEEE Access*, Vol. 14. DOI: [10.1109/ACCESS.2026.3658594](https://doi.org/10.1109/ACCESS.2026.3658594) *(Diperiksa melalui abstrak & metadata terindeks, bukan full-text)*
10. **Vimala, M., Nandhini, M., Jasmine, S., Kumar, P. R., & Ramasamy, S. (2026).** *Implementation of a Lightweight Deep Learning Model for Detecting Driver Fatigue*. *Franklin Open*, Vol. 15, 100547. DOI: [10.1016/j.fraope.2026.100547](https://doi.org/10.1016/j.fraope.2026.100547) *(Diperiksa melalui abstrak & metadata terindeks, bukan full-text)*
11. **Weng, C.-H., Lai, Y.-H., & Lai, S.-H. (2017).** *Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network* (NTHU-DDD). ACCV 2016 Workshops. DOI: [10.1007/978-3-319-54526-4_12](https://doi.org/10.1007/978-3-319-54526-4_12) *(Diperiksa melalui metadata/abstrak publikasi)*
