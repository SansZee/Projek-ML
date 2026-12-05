# Rencana Training Multimodal Emotion Recognition

## Steps

- [x] Bekukan dataset, label protocol, dan kontrak eksperimen.
- [x] Bangun manifest training, preprocessing, dan pembagian film-level.
- [x] Validasi loader dan jalankan smoke test tanpa training penuh.
- [ ] Selesaikan pencarian & fine-tuning encoder unimodal (`02b`, `03b`, `04b`/`04c`) dan kunci 1 encoder terbaik per modalitas.
- [ ] Latih serta bandingkan strategi fusion menggunakan encoder-encoder terbaik terpilih dengan protokol fold yang sama.
- [ ] Jalankan ablation trimodal vs bimodal vs unimodal tanpa kebocoran fold.
- [ ] Evaluasi, analisis keterbatasan, dan dokumentasikan hasil yang reproducible.

## Kondisi awal yang sudah diketahui

- Dataset lokal `dataset-maker/dataset-final/` berisi 4.488 klip dan 22 film.
- `video/`, `audio/`, `faces/`, dan `text/` masing-masing memiliki 4.488 file. Metadata dataset juga sudah mencakup 4.488 baris.
- Video adalah klip full-frame 720p; `faces/` berisi crop wajah dominan 224×224 @ 5 fps yang dibuat memakai pipeline wajah proyek. Audio WAV 16 kHz mono; teks berbahasa Inggris.
- Distribusi label: netral 1.505, senang 869, takut 598, marah 563, sedih 481, terkejut 396, jijik 76.
- Audit 4.488 WAV: median 3,29 s, p90 5,44 s, p99 8,72 s, maksimum 10,001 s; jangan pad semua klip menjadi 10 s. Gunakan padding dinamis per batch dan mask.
- Semua path video/audio/teks yang diperiksa ada dan teks kosong 0; 217 teks berisi kurang dari 3 kata. Jangan buang otomatis; cek sebagai subgroup saat analisis.
- `jijik` tersebar di 16 film, tetapi beberapa film hanya menyumbang 1 sampel. Komposisi fold wajib diperiksa sebelum dikunci.
- Metadata aktor belum lengkap: 27/260 baris `actor_label` terisi, 364 klip tanpa `actor_key`, dan ada aktor yang diketahui muncul di dua film. Film-level split tidak menjamin actor-independent evaluation.
- Label hasil anotasi manusia, tetapi mayoritas berstatus tunggal (satu anotator). Reliabilitas label perlu diperlakukan sebagai keterbatasan, bukan dianggap sempurna.
- Hasil dan asumsi training lama tidak menjadi dasar klaim. Kode lama tidak dihapus; eksperimen baru dibuat terpisah dan bersih.
- Media tidak masuk Git karena aturan ignore; bagikan/sinkronkan media melalui penyimpanan dataset, bukan mengandalkan `git pull`.

## Status kesiapan data (1 Desember 2026)

- `training/data_pipeline.py` membangun manifest, peta label 6/7 kelas, dan fold assignment film-level.
- `training/prepared/manifest.csv` berisi 4.488 klip; `folds.csv` memakai satu outer 5-fold assignment (`split_seed=42`) dengan inner validation per outer fold. Semua film dijaga utuh dan setiap train/validation/test memiliki enam kelas utama.
- Smoke test membaca teks, WAV dan crop wajah dari satu sampel per kelas; semua 7 kelas lolos. Audio dibaca sepanjang aslinya, wajah diambil sampai 16 frame, dan collator melakukan dynamic padding + mask.
- Teks tetap berupa string sampai tokenizer dipilih; `tokenize_text_batch` menerima tokenizer model yang nanti disepakati.
- Output di `training/prepared/` di-ignore Git dan dibuat ulang dengan `uv run --project dataset-maker --extra stats python -m training.data_pipeline`.
- Ini baru kesiapan input; model belum dilatih. Collator menghasilkan NumPy batch yang dikonversi ke tensor oleh training loop.

## 1. Bekukan dataset dan protokol

1. Verifikasi hash dan jumlah file dataset sebelum eksperimen dimulai; simpan versi sumber dalam metadata run.
2. Bekukan label yang digunakan dan jangan regenerasi seleksi di tengah eksperimen.
3. Pertahankan metadata `confidence`, `status`, `n_raters`, `agreement`, `film_id`, `actor_key`, dan timestamp sejauh tersedia.
4. Protokol kelas yang diusulkan:
   - Utama: 6 kelas tanpa `jijik` (4.412 klip).
   - Tambahan: 7 kelas termasuk `jijik` (4.488 klip), laporkan sebagai eksperimen sekunder karena hanya ada 76 klip.
   - Jangan gabungkan `jijik` dengan `marah` tanpa dasar taksonomi yang disepakati.
5. Catat keterbatasan label: mayoritas label hanya dinilai satu anotator; jangan menafsirkan agreement tinggi pada baris tunggal sebagai inter-rater reliability.

**Keputusan yang sudah dikunci:** memakai 6 kelas (`senang`, `sedih`, `marah`, `takut`, `netral`, `terkejut`; 4.412 klip) sebagai hasil utama dan 7 kelas (menambahkan `jijik`; 4.488 klip) sebagai analisis sekunder.

## 2. Manifest training dan pembagian data

1. Buat satu manifest kanonik, satu baris per `clip_id`, berisi sekurangnya:
   `clip_id`, `utterance_id`, `film_id`, `label`, `label_idx`, `include_primary`, `duration_s`, `confidence`, `status`, `n_raters`, `agreement`, `actor_key`, `text`, serta path video/audio/wajah/teks.
2. Pisahkan label mapping 6 kelas dan 7 kelas agar indeks kelas tidak ambigu.
3. Validasi sebelum training:
   - tidak ada ID duplikat;
   - semua path media ada dan dapat dibaca;
   - teks tidak kosong;
   - jumlah dan label sesuai dataset yang dibekukan;
   - panjang audio/video sesuai metadata dalam toleransi yang ditentukan.
   - jika syarat gagal, hentikan validasi dan laporkan ID yang bermasalah; jangan membuang atau mengisi sampel diam-diam. Modality dropout adalah eksperimen augmentasi terpisah, bukan pengganti data yang hilang.
4. Buat satu **outer 5-fold assignment berkelompok berdasarkan `film_id`**, stratifikasi dengan komposisi enam kelas utama, gunakan `split_seed` tetap (usulan 42), lalu simpan dan kunci assignment sebelum training. Tiga seed training bukan seed pembagian fold.
5. Untuk setiap outer fold, jalankan training dengan `model_seed` 42, 123, dan 2026. Semua model memakai film train/validation/test yang sama.
6. Outer fold menjadi test; film test tidak boleh dipakai untuk tuning, early stopping, kalibrasi, atau pemilihan model. Di dalam outer-train tentukan inner validation group-level secara terpisah dan simpan assignment-nya.
7. Pakai `StratifiedGroupKFold` atau pembagian group-stratified tervalidasi. Periksa nol kebocoran film, ukuran fold, dan dukungan setiap kelas; jangan pilih assignment berdasarkan performa model.
8. Kunci semua outer/inner assignment sekali dan pakai untuk baseline, fusion, serta ablation. Install `scikit-learn` di environment training bila diperlukan; paket ini belum tersedia di environment audit `dataset-maker`.
9. Film-level split adalah klaim utama; aktor yang sama masih mungkin muncul di lintas film karena label aktor tidak lengkap. Audit nama aktor utama yang tersedia dan nyatakan risiko ini; jangan klaim actor-independent evaluation.

## 3. Preprocessing dan loader

### Visual

- Pakai `faces/<clip_id>.mp4` hasil pipeline deteksi/crop wajah yang sama dengan anotasi; jangan menambah active-speaker detection pada eksperimen utama.
- Ambil sampai 16 frame merata dari sequence crop. Jika klip memiliki kurang dari 16 frame, gunakan frame yang ada; batch melakukan padding dinamis dan menyertakan mask.
- Augmentasi visual hanya pada train; validation dan test memakai preprocessing deterministik.
- Full-frame video dapat menjadi ablasi konteks terpisah, bukan mengganti input utama.

### Audio

- Baca WAV mono 16 kHz tanpa pemotongan paksa 10 detik. Pakai dynamic padding ke durasi terpanjang dalam batch, attention mask, serta batas pengaman maksimum 20 detik (`max_audio_seconds=20.0`) untuk mencegah OOM saat fine-tuning.
- Encoder pretrained menerima raw waveform sesuai processor/model-nya.

### Teks

- Tokenisasi dialog Inggris dengan tokenizer yang cocok dengan backbone.
- Batas awal 128 token, `attention_mask` wajib; preprocessing tokenizer dibekukan dan dicatat versinya.

### Smoke test

- Periksa batch kecil dari semua modalitas: bentuk tensor, nilai finite, sample rate, jumlah frame, label, dan pembacaan file.
- Visualisasikan beberapa sequence face crop secara manual untuk memastikan crop masuk akal. Face dominan mungkin bukan pembicara; dokumentasikan sebagai limitasi.
- Belum memulai training penuh sebelum tes ini lolos.

## 4. Pencarian dan seleksi encoder unimodal

Protokol rinci pencarian encoder mengacu pada `training/docs/metodologi.md` dan dieksekusi oleh `training/encoder_search.py` pada 5 outer fold × 3 seed (`42`, `123`, `2026`):

1. **Tahap A (*Frozen Screening*):** Membekukan encoder, men-cache embedding (teks: *attention-masked mean pooling*; audio: *mean+std*; visual: *mean+std* hingga 16 frame), lalu melatih linear head pada grid `lr` dan `weight_decay`.
2. **Tahap B (*Fine-Tuning* Semua Kandidat):** Seluruh kandidat pada suatu modalitas di-fine-tune pada setiap outer fold dengan *linear warmup 10% + cosine decay*, class-weighted `CrossEntropyLoss` (dihitung dari train fold saja), AMP FP16, dan *early stopping* validation.
3. **Seleksi Pemenang per Modalitas:** Satu encoder terbaik per modalitas dipilih dari **rata-rata `val_macro_f1` Tahap B lintas 5 outer fold** (bukan dari Tahap A dan bukan dari outer-test).
4. **Kandidat & Batas bawah:** Sertakan majority-class baseline sebagai batas bawah. Semua checkpoint `.pt` (`fold{f}_{candidate}_seed{s}.pt`) dan `oof_predictions.csv` disimpan untuk seluruh kandidat agar evaluasi lanjutan dan fusion tidak perlu training ulang.

Jangan memuat tiga encoder besar untuk *full fine-tuning* serentak pada GPU 6–8 GB.

## 5. Strategi fusion dengan encoder-encoder terbaik

Setelah masing-masing 1 encoder terbaik untuk **Teks**, **Audio**, dan **Visual** dikunci dari Tahap B, lakukan eksperimen fusion dengan protokol fold, seed, dan metrik yang sama:

| Strategi | Rencana operasional |
|---|---|
| **Late Fusion** (Baseline) | Menggabungkan probabilitas `oof_predictions.csv` dari 3 encoder terbaik per fold (rata-rata terbobot / *meta-classifier* Logistic Regression yang dituning di inner validation tiap fold). |
| **Feature Concat + MLP** (*Intermediate Fusion*) | Mengekstrak fitur dari checkpoint terbaik masing-masing encoder (per fold, tanpa kebocoran test), memproyeksikan tiap modalitas ke dimensi seragam (mis. `256-d` + `LayerNorm`), `concatenate`, lalu melatih MLP classifier. |
| **Gated Multimodal Fusion** | Menambahkan *gating network* di atas proyeksi `256-d` tiap modalitas sehingga model dapat mengecilkan bobot modalitas yang sedang *noisy*/rusak pada suatu klip (mis. wajah gelap atau audio tertutup musik latar). |
| **Cross-Modal Attention** | Memproyeksikan representasi/sequence dari 3 encoder ke dimensi bersama, menerapkan *cross-attention* (dengan *padding mask* dan *modality encoding*), lalu pooling dan classifier. |

Untuk menjaga perbandingan tetap adil dan aman di VRAM 6–8 GB, seluruh strategi *joint/intermediate fusion* menggunakan **3 encoder terbaik yang sama**, dilatih di atas *fold-specific features* atau dengan backbone encoder dibekukan / *partial unfreeze* blok akhir saja.

## 6. Ablation dan evaluasi lanjutan

1. Pada arsitektur fusion pemenang, jalankan **ablation 7 kombinasi modalitas**: `text`, `audio`, `visual`, `text+audio`, `text+visual`, `audio+visual`, dan `text+audio+visual` pada 5 outer fold yang sama.
2. Gunakan *modality dropout* hanya jika direncanakan sejak awal, lalu samakan protokol antar-model yang dibandingkan.
3. Tuning hyperparameter fusion (LR, dropout, dimensi proyeksi, bobot gate/loss) dilakukan hanya pada **inner validation** di dalam outer-train. `outer-test` tidak disentuh selama tuning atau pemilihan arsitektur.
4. Evaluasi sekunder **7-kelas** (memasukkan kembali 76 klip `jijik`) dijalankan setelah model fusion utama terkunci.
5. Jika komputasi dibagi ke beberapa laptop, samakan hash `manifest.csv`/`folds.csv`, revision checkpoint, preprocessing, dan versi environment.

## 7. Evaluasi dan pelaporan

- Metrik utama: **Macro-F1**.
- Metrik pendamping: accuracy, precision/recall/F1 per kelas, balanced accuracy, confusion matrix.
- Laporkan hasil per fold dan seed serta mean ± standard deviation; pisahkan variasi antar-seed training dari variasi antar-fold.
- Untuk ringkasan utama, rata-ratakan 3 training seed di dalam setiap outer fold, lalu laporkan mean/std dari 5 nilai fold; tampilkan variasi antar-seed secara terpisah.
- Simpan prediksi outer-test per seed dan buat OOF predictions per seed; jika dirata-ratakan antar-seed, laporkan sebagai hasil ensemble terpisah.
- Jangan menganggap 15 skor (5 fold × 3 model seed) sebagai 15 observasi independen untuk uji signifikansi; grup independennya tetap film dan jumlahnya hanya 22.
- Analisis error menurut kelas, film, durasi, confidence, dan status anotasi jika metadata mendukung.
- Laporkan hasil 6 kelas sebagai utama setelah keputusan disetujui; 7 kelas termasuk `jijik` sebagai sekunder.

## 8. Artefak dan reproduksibilitas

Simpan untuk setiap run:

- hash dataset/manifest/fold, config dan seed;
- nama serta versi backbone/tokenizer/processor;
- konfigurasi preprocessing dan augmentasi;
- log train/validation, metrik outer-test, prediksi out-of-fold dan confusion matrix;
- checkpoint model terbaik dan environment versions.

Susun laporan akhir yang membedakan hasil, keterbatasan, dan keputusan metodologi. Bahas sekurangnya: 22 film, imbalance kelas, jumlah kecil `jijik`, mayoritas label tunggal, perbedaan ekspresi wajah dan emosi dialog, musik/efek suara, serta risiko face crop memilih orang yang bukan pembicara.

## Batas rencana

- Tidak menghapus pipeline/dataset lama; eksperimen baru dipisah di `training/encoder_search_results/` dan folder fusion terpisah agar asal-usul hasil jelas.
- Target compute pelatihan: GPU laptop 6–8 GB VRAM (termasuk mesin RTX 5060 Laptop 8 GB dan RTX 4050 Laptop 6 GB yang sudah diverifikasi).
