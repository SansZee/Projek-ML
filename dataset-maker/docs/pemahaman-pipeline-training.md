# Memahami Pipeline Training Multimodal Emotion Recognition

Dokumen ini merangkum konsep pipeline training berdasarkan
[`rencana-training-mer.md`](rencana-training-mer.md). Tujuannya agar seluruh tim
punya gambaran yang sama: apa yang dilakukan, mengapa, dan di bagian mana
keputusan masih terbuka.

> Status: **ringkasan pemahaman**, bukan pengganti rencana. Bila ada perbedaan,
> `rencana-training-mer.md` yang berlaku.
>
> `rencana-pelatihan.md` adalah **dokumen lama** dan tidak dipakai sebagai
> protokol eksperimen baru (angka, split, dan asumsinya berbeda).

---

## 1. Gambaran besar

Alurnya satu arah, dari data mentah sampai laporan:

```text
Bekukan dataset & label
        ↓
Manifest kanonik (satu baris per clip_id)
        ↓
Preprocessing per modalitas (visual / audio / teks)
        ↓
Smoke test (cek loader sebelum training)
        ↓
Outer 5-fold berdasarkan film + inner validation
        ↓
Baseline unimodal (pendukung dan ternak backbone)
        ↓
Empat strategi fusion dengan protokol yang sama
        ↓
Ablation 7 kombinasi modalitas
        ↓
Hyperparameter tuning (inner validation) + fine-tuning selektif
        ↓
Evaluasi outer-test, artefak, dan pelaporan keterbatasan
```

Tiga prinsip yang mengikat seluruh pipeline:

1. **Satu dataset, satu label protocol, satu assignment fold** untuk semua model.
2. **Outer-test tidak pernah dipakai** untuk tuning, early stopping, kalibrasi,
   atau pemilihan model.
3. **Hasil harus bisa ditelusuri** (hash, config, seed, versi model).

---

## 2. Kondisi dataset saat ini

| Hal | Kondisi |
|---|---|
| Jumlah klip | 4.488 klip dari 22 film |
| Modalitas | `video/`, `audio/`, `faces/`, `text/` — masing-masing 4.488 file |
| Visual | klip full-frame 720p; `faces/` = crop wajah dominan 224×224 @ 5 fps |
| Audio | WAV 16 kHz mono, median 3,29 s, maksimum 10,001 s |
| Teks | dialog berbahasa Inggris; 217 klip < 3 kata; tidak ada teks kosong |
| Distribusi label | netral 1.505, senang 869, takut 598, marah 563, sedih 481, terkejut 396, jijik 76 |
| Metadata aktor | belum lengkap: 27/260 `actor_label` terisi, 364 klip tanpa `actor_key` |
| Kualitas label | mayoritas hanya dinilai **satu anotator** |

Implikasi langsung:

- `jijik` sangat langka (76 klip) → perlu perlakuan khusus.
- Audio jangan dipad semua ke 10 detik → pakai dynamic padding.
- Film-level split **bukan** jaminan actor-independent.

---

## 3. Tahap 0 — Bekukan dataset dan label protocol

**Tujuan:** memastikan semua model dibandingkan pada data dan aturan yang sama.

Yang dibekukan:

1. **Isi dataset** — hash dan jumlah file diperiksa, versi sumber dicatat di
   metadata run.
2. **Pemilihan sampel** — klip mana yang masuk, dengan aturan yang tidak
   diubah di tengah eksperimen.
3. **Makna label** — daftar kelas, mapping label → indeks, dan perlakuan kelas
   langka.

Label mapping **6 kelas dan 7 kelas harus dipisah**, supaya indeks kelas tidak
ambigu.

Metadata yang dipertahankan: `confidence`, `status`, `n_raters`, `agreement`,
`film_id`, `actor_key`, timestamp.

**Cakupan kelas (perlu persetujuan):**

| Protokol | Isi | Jumlah klip | Posisi |
|---|---|---|---|
| Utama | 6 kelas tanpa `jijik` | 4.412 | hasil utama |
| Sekunder | 7 kelas termasuk `jijik` | 4.488 | eksperimen tambahan |

Jangan menggabungkan `jijik` dengan `marah` tanpa dasar taksonomi yang
disepakati.

**Catatan penting:** `agreement` pada baris yang hanya punya satu penilai
**bukan** inter-rater reliability. Reliabilitas label adalah keterbatasan, bukan
angka yang bisa diklaim sebagai bukti label sempurna.

---

## 4. Tahap 1 — Manifest kanonik

Satu tabel, **satu baris per `clip_id`**, berisi minimal:

`clip_id`, `utterance_id`, `film_id`, `label`, `label_idx`, `include_primary`,
`duration_s`, `confidence`, `status`, `n_raters`, `agreement`, `actor_key`,
`text`, serta path video/audio/wajah/teks.

Validasi sebelum training:

- tidak ada ID duplikat;
- semua path media ada dan bisa dibaca;
- teks tidak kosong;
- jumlah dan label sesuai dataset yang dibekukan;
- panjang audio/video sesuai metadata dalam toleransi yang ditentukan.

**Aturan gagal:** bila validasi gagal, **hentikan** dan laporkan ID bermasalah.
Jangan membuang atau mengisi sampel secara diam-diam. Modality dropout adalah
eksperimen augmentasi terpisah, bukan cara menutupi data yang hilang.

---

## 5. Tahap 2 — Preprocessing per modalitas

### Visual

- Input utama: `faces/<clip_id>.mp4` (crop wajah dari pipeline yang sama dengan
  saat anotasi).
- Ambil **16 frame merata** dari sequence.
- Klip pendek: ulangi frame + mask agar panjang batch konsisten.
- Augmentasi **hanya** di train; validation/test deterministik.
- Full-frame video → ablasi konteks terpisah, bukan pengganti input utama.
- Tanpa active-speaker detection pada eksperimen utama.

**Keterbatasan:** wajah dominan di crop **bisa bukan pembicara**.

### Audio

- WAV mono 16 kHz, tanpa memotong konten.
- **Dynamic padding** ke durasi terpanjang dalam batch + attention mask.
- Length-bucketing opsional.
- Maksimum 10,001 s adalah batas verifikasi, **bukan** panjang padding tetap.
- Baseline ringan boleh pakai log-Mel; encoder pretrained menerima waveform
  lewat processor masing-masing.

### Teks

- **Token** = potongan teks yang dikenali model (bisa kata, bagian kata, atau
  tanda baca). Token ≠ kata.
- Tokenisasi dialog Inggris dengan tokenizer yang cocok dengan backbone.
- Batas awal **128 token** (maksimum, bukan target), `attention_mask` wajib.
- Versi tokenizer/preprocessing dibekukan dan dicatat.

### Smoke test

Sebelum training penuh, periksa batch kecil dari semua modalitas:

- bentuk tensor, nilai *finite* (bukan NaN/inf);
- sample rate, jumlah frame;
- label, pembacaan file;
- visualisasi manual beberapa sequence face crop.

Belum boleh mulai training penuh sebelum ini lolos.

---

## 6. Tahap 3 — Split, fold, dan seed

Ini bagian yang paling sering disalahpahami.

### Outer 5-fold berbasis film

- Data dibagi menjadi 5 fold. **Klip dari film yang sama selalu berada di fold
  yang sama** — kelompoknya `film_id`, bukan klip acak.
- Stratifikasi: komposisi kelas dijaga sebisa mungkin
  (`StratifiedGroupKFold` atau group-stratified tervalidasi).
- `split_seed` tetap (usulan 42). Assignment **disimpan dan dikunci** sebelum
  training.
- Assignment dipakai untuk **semua** model (baseline, fusion, ablation).

### Outer fold itu apa?

Satu putaran evaluasi:

```text
Putaran 1: outer-train (film selain fold 1) → latih → uji outer-test (fold 1)
Putaran 2: outer-train (film selain fold 2) → latih → uji outer-test (fold 2)
...
Putaran 5: outer-train (film selain fold 5) → latih → uji outer-test (fold 5)
```

Setiap film menjadi data uji tepat sekali. Skor tiap fold dirangkum menjadi
mean ± std.

**Mengapa berbasis film?** Kalau klip diacak per klip, klip dari film yang sama
bisa muncul di train dan test. Model lalu tampak pintar karena sudah "melihat"
film tersebut. Evaluasi jadi terlalu optimis.

### Inner validation

Outer-test harus bersih. Karena itu, **di dalam outer-train** dibuat
pembagian validation tersendiri (group-level, berbasis film juga), lalu
assignment-nya disimpan.

| Bagian | Boleh dipakai untuk |
|---|---|
| inner validation | tuning, early stopping, kalibrasi, pemilihan model |
| outer-test | **hanya** evaluasi akhir |

Ini disebut evaluasi **nested**. Jumlah dan detail pembagian inner validation
belum ditetapkan di rencana.

### Seed

| Seed | Fungsi |
|---|---|
| `split_seed` (42) | membentuk dan mengunci fold; **tidak berubah** |
| `model_seed` (42, 123, 2026) | pengacakan training di fold yang sama |

Tiga seed training **bukan** seed pembagian fold, dan **bukan** tiga kelompok
film baru.

### Batas klaim

- Film-level split menguji generalisasi ke **film berbeda**.
- Karena `actor_key` tidak lengkap, aktor yang sama masih mungkin muncul di
  train dan test lewat film berbeda.
- **Jangan** mengklaim actor-independent evaluation.

---

## 7. Tahap 4 — Baseline unimodal

Tujuan: punya pembanding dan tahu modalitas mana yang informatif.

| Modalitas | Baseline ringan | Pembanding pretrained |
|---|---|---|
| Teks | TF-IDF + classifier ringan (sanity) | encoder bahasa Inggris + head |
| Audio | log-Mel + CRNN | satu encoder pretrained (mis. wav2vec2 / HuBERT) |
| Visual | CNN frame wajah + temporal pooling / GRU kecil | backbone lebih besar |

Aturan:

- Sertakan **majority-class baseline** sebagai batas bawah.
- Mulai dari **frozen pretrained feature + classifier head** (hemat VRAM,
  mudah direproduksi).
- Class weights dihitung **dari train fold saja**.
- Strategi imbalance harus **sama** pada semua model pembanding.
- Validation/test **tidak** di-oversample.
- Fold, seed, dan metrik harus sama dengan eksperimen fusion.

Catatan VRAM: asumsi perencanaan GPU 8 GB. Jangan memuat tiga encoder besar
untuk fine-tuning sekaligus.

---

## 8. Tahap 5 — Empat strategi fusion

Fusion = cara menggabungkan modalitas. Bedanya terutama **kapan** penggabungan
terjadi.

| Strategi | Kapan digabung | Rencana operasional |
|---|---|---|
| **Early fusion** | paling awal, sebelum shared encoder | fitur awal per modalitas (log-Mel, fitur frame wajah, embedding token sebelum contextual encoder) → proyeksikan ke dimensi sama → tambah modality/position embedding → concat sequence → shared encoder |
| **Intermediate fusion** | setelah tiap modalitas di-encode | encoder per modalitas → proyeksi ke dimensi kompatibel → concat → classifier/MLP bersama |
| **Late fusion** | setelah prediksi | classifier unimodal → probabilitas → **rata-rata** probabilitas sebagai baseline tetap; bobot/kalibrasi hanya dari validation |
| **Cross-attention** | saat pemrosesan sequence | proyeksi sequence ke dimensi bersama + positional/modality encoding + padding mask → cross-attention → pooling → classifier. Contoh awal: teks sebagai query ke audio & visual |

Hal yang sering tertukar:

- **Early ≠ Intermediate.** Early menggabungkan **fitur awal** lalu satu shared
  encoder memproses semuanya. Intermediate menggabungkan **embedding hasil
  encoder** masing-masing.
- **Late fusion** bukan "voting kesepakatan"; rencananya rata-rata
  probabilitas, dan itu jadi baseline tetap.
- **Cross-attention** bekerja di tingkat fitur/sequence, bukan di tingkat
  probabilitas akhir.
- Teks **tidak punya timestamp per kata** → jangan klaim word-to-frame
  alignment.

Agar perbandingan adil: data, fold, seed, metrik, dan encoder dasar dibuat sama
sejauh mungkin. Bila Early Fusion memakai front-end berbeda, **nyatakan
batasnya secara eksplisit**.

**Perlu keputusan:** tetapkan backbone/front-end ringan untuk Early Fusion dan
ukur biayanya di GPU 8 GB. Jika tidak feasible, jangan mengganti nama
Intermediate menjadi Early.

---

## 9. Tahap 6 — Ablation 7 kombinasi

Dijalankan pada kandidat fusion utama:

1. `text`
2. `audio`
3. `visual`
4. `text + audio`
5. `text + visual`
6. `audio + visual`
7. `text + audio + visual`

Tujuannya melihat kontribusi tiap modalitas dan menjawab: apakah menambahkan
audio & visual benar-benar menaikkan Macro-F1?

Modality dropout hanya dipakai bila direncanakan **sejak awal**, dan
protokolnya harus sama antar-model yang dibandingkan.

---

## 10. Tahap 7 — Tuning dan fine-tuning selektif

### Tuning

- Hanya pada **inner validation** di outer-train.
- Simpan semua konfigurasi yang diuji.
- Outer-test tidak disentuh.
- Jangan mengklaim skor outer CV sebagai estimasi unbiased model pemenang bila
  pemenangnya dipilih dari outer-test.

### Fine-tuning

- Dilakukan **setelah** baseline beku dan fusion selesai.
- Pilih **paling banyak satu atau dua backbone terbaik**.
- Per outer fold, hanya memakai data **train fold**.
- Early stopping pada inner validation.
- Evaluasi **sekali** pada outer-test.
- Satu backbone aktif pada satu waktu; mixed precision, gradient accumulation
  bila perlu.

### Cache fitur

| Sumber fitur | Boleh di-cache sekali untuk semua sampel? |
|---|---|
| Backbone **frozen** (tidak beradaptasi pada data proyek) | Boleh |
| Backbone yang **di-fine-tune** | Tidak — harus dibuat terpisah untuk setiap fold |

Mengekstrak fitur dari model yang di-fine-tune pada data campuran akan merusak
validitas fold.

### Pembagian kerja antar-komputer

Jika komputasi dibagi, samakan hash dataset, model, preprocessing, dan split;
gabungkan hasil/cache memakai ID yang jelas.

---

## 11. Tahap 8 — Evaluasi

**Metrik utama: Macro-F1.** Kelas berbobot sama, sehingga kelas mayoritas tidak
mendominasi penilaian.

Metrik pendamping: accuracy, precision/recall/F1 per kelas, balanced accuracy,
confusion matrix.

Cara pelaporan:

- Hasil per fold dan per seed.
- **Rata-ratakan 3 seed di dalam tiap outer fold**, lalu laporkan mean/std dari
  5 nilai fold.
- Tampilkan variasi **antar-seed** secara terpisah dari variasi **antar-fold**.
- Simpan prediksi outer-test per seed dan OOF prediction per seed. Jika
  dirata-ratakan antar-seed, laporkan sebagai **ensemble terpisah**.

Peringatan statistik: 15 skor (5 fold × 3 seed) **bukan** 15 observasi
independen. Kelompok independennya tetap film, dan jumlahnya hanya 22.

Analisis error: per kelas, film, durasi, confidence, dan status anotasi.

Pelaporan hasil: 6 kelas sebagai utama (setelah disetujui), 7 kelas sebagai
sekunder.

---

## 12. Tahap 9 — Artefak dan reproducibility

Simpan untuk setiap run:

- hash dataset / manifest / fold;
- config dan seed;
- nama serta versi backbone / tokenizer / processor;
- konfigurasi preprocessing dan augmentasi;
- log train/validation, metrik outer-test, prediksi OOF, confusion matrix;
- checkpoint terbaik dan versi environment.

---

## 13. Batasan yang wajib disebut di laporan

1. Hanya **22 film** — jumlah kelompok independen sangat kecil.
2. **Imbalance kelas**, terutama `jijik` (76 klip).
3. Mayoritas label hanya dinilai **satu anotator**.
4. Ekspresi wajah ≠ emosi dialog; konteks film bisa menyesatkan.
5. Musik dan efek suara dapat mengganggu sinyal emosi di audio.
6. Crop wajah dominan **bisa bukan pembicara**.
7. Film-level split **bukan** actor-independent evaluation.
8. Media tidak masuk Git — sinkronkan lewat penyimpanan dataset, bukan
   `git pull`.

---

## 14. Istilah singkat

| Istilah | Arti |
|---|---|
| Klip / `clip_id` | unit sampel; satu potongan data berlabel |
| `film_id` | identitas film; dipakai sebagai kelompok saat split |
| `actor_key` | identitas aktor; cakupannya belum lengkap |
| Modalitas | jenis masukan: teks, audio, visual |
| Unimodal | model yang hanya memakai satu modalitas |
| Early / Intermediate / Late / Cross-attention | empat strategi fusion (lihat §8) |
| Outer fold | satu putaran evaluasi; satu kelompok film jadi test |
| Inner validation | validation di dalam outer-train, untuk tuning |
| `split_seed` | seed pembentuk fold |
| `model_seed` | seed pengacakan training |
| OOF prediction | prediksi untuk sampel yang tidak dipakai melatih model tersebut |
| Macro-F1 | F1 per kelas lalu dirata-ratakan |
| Token | potongan teks yang dikenali tokenizer; bukan selalu kata |
| Dynamic padding | padding hanya sampai panjang terpanjang dalam batch |
| Smoke test | cek batch kecil sebelum training penuh |
| Frozen feature | fitur dari encoder yang bobotnya tidak diubah |
| Fine-tuning | melatih ulang sebagian/seluruh bobot encoder pretrained |

---

## 15. Hal yang masih perlu diputuskan

- [ ] Setujui **6 kelas** sebagai hasil utama dan **7 kelas** sebagai sekunder.
- [ ] Tetapkan backbone/front-end untuk Early Fusion dan ukur di GPU 8 GB.
- [ ] Tetapkan jumlah dan cara pembagian **inner validation**.
- [ ] Verifikasi spesifikasi GPU dan estimasi waktu sebelum run panjang.
- [ ] Cek dukungan kelas, terutama `jijik`, pada setiap fold sebelum assignment
      dikunci.
- [ ] Putuskan strategi imbalance yang dipakai seragam (class weights, focal
      loss, dll.).

---

## 16. Benang merah

Bekukan data → buat manifest → siapkan input per modalitas → split berbasis
film dengan inner validation → latih baseline unimodal → bandingkan empat
fusion → ablation → tuning terbatas dan fine-tuning selektif → evaluasi pada
outer-test yang tidak pernah disentuh → simpan artefak dan laporkan
keterbatasan.

Kalau satu langkah melompat (misalnya memilih model dari skor outer-test, atau
mengganti isi dataset di tengah jalan), seluruh perbandingan kehilangan
makna.
