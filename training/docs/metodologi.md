# Metodologi pencarian encoder per modalitas

## 1. Tujuan dan batas klaim

Eksperimen ini memilih representasi visual, audio, dan teks yang paling berguna untuk klasifikasi emosi ujaran pada dataset proyek. Pencarian dilakukan per modalitas pada perangkat berbeda, tetapi memakai manifest, fold, kelas, metrik, seed, dan prosedur seleksi yang sama.

Hasil utama adalah **perbandingan transfer checkpoint**: seberapa baik bobot pretrained yang ditetapkan menghasilkan representasi dan performa pada data proyek. Ini bukan eksperimen kausal yang membuktikan arsitektur saja menyebabkan perbedaan skor. Dataset dan skala pretraining dikontrol semaksimal mungkin; perbedaan tujuan pretraining memang menjadi faktor yang diuji pada pasangan teks dan audio. Perbedaan recipe/update pada checkpoint visual dicatat sebagai ancaman validitas.

## 2. Dataset dan target

Input kanonis ialah `training/prepared/manifest.csv` dan `training/prepared/folds.csv`, dibangun dari `dataset-maker/dataset-final/`. Manifest mencatat 4.488 klip dari 22 film. Protokol utama memakai 4.412 klip dengan enam kelas, dalam urutan indeks berikut:

| Indeks | Label | Jumlah klip |
|---:|---|---:|
| 0 | senang | 869 |
| 1 | sedih | 481 |
| 2 | marah | 563 |
| 3 | takut | 598 |
| 4 | netral | 1.505 |
| 5 | terkejut | 396 |

Kelas `jijik` (76 klip) **tidak digabungkan** dengan `marah`; kelas tersebut dikeluarkan dari eksperimen utama karena jumlahnya kecil dan hanya menjadi analisis sekunder 7-kelas setelah pencarian utama.

Ketiga modalitas merepresentasikan ujaran/klip yang sama: transkrip bahasa Inggris, waveform ujaran, dan crop wajah dominan. Klip dari film yang sama tidak boleh tersebar antar-role dalam suatu outer fold.

## 3. Protokol evaluasi dan pencegahan kebocoran

`folds.csv` dikunci sebelum eksperimen. Ia berisi lima outer fold film-level; untuk setiap outer fold, film pada data outer-train dibagi lagi menjadi satu kelompok train dan satu kelompok validation. Ini adalah **nested group holdout**, bukan inner 5-fold. Konfigurasi yang tercatat:

- outer split seed: `42`;
- inner validation seeds: `1042` sampai `1046`;
- training seeds: `42`, `123`, `2026`;
- metric utama: macro-F1 enam kelas;
- metric pendamping: accuracy.

Sebelum run, setiap notebook memverifikasi SHA-256 manifest dan fold terhadap `prepare_meta.json`, jumlah baris, role, kelas, serta pemisahan film. Jika hash berbeda, run berhenti. Dengan demikian notebook dari laptop berbeda tidak membuat split lokal yang berbeda diam-diam.

Cache embedding menjalankan forward pass **frozen** pada klip primary tanpa menyertakan label ke batch encoder, tanpa mengestimasi statistik dari test, dan tanpa gradient update. Hanya embedding train/validation yang digunakan untuk melatih head. Label outer-test dibaca saat preflight hanya untuk memeriksa cakupan kelas, lalu dipakai untuk metrik final per fold; tidak ada skor test yang masuk ke seleksi.

Seleksi dilakukan **berdasarkan validation lintas outer fold pada Tahap B (setelah fine-tuning)**. Tahap A (*frozen probe*) memilih konfigurasi head per kandidat dan menjadi baseline representasi sebelum adaptasi, **bukan** untuk mengunci pemenang final. Pada Tahap B, seluruh kandidat di-fine-tune pada setiap outer fold dan epoch terbaik dipilih dari validation fold tersebut. Setelah checkpoint terbaik terkunci, setiap kandidat dievaluasi di outer-test fold yang bersangkutan untuk menghasilkan prediksi out-of-fold (OOF) yang utuh. Outer-test tidak dipakai untuk memilih encoder, learning rate, checkpoint, atau epoch.

Hasil outer-test mengestimasi performa generalisasi tiap kandidat. Satu encoder final per modalitas yang akan dipakai untuk fusion ditentukan dari **rata-rata skor validation Tahap B lintas 5 outer fold**, bukan dari outer-test. Prinsip ini menghindari *selection bias* yang dibahas Cawley & Talbot (2010) dan Varma & Simon (2006), sekaligus memastikan kandidat yang membutuhkan fine-tuning (seperti ELECTRA atau ViT/Speech SSL) tidak tersingkir secara prematur oleh skor *frozen probe*.

## 4. Kurasi model dan alasan pemilihan

### 4.1 Teks: BERT-base-uncased vs ELECTRA-base-discriminator

| Checkpoint (revision terkunci) | Kapasitas | Sumber/tujuan pretraining | Alasan |
|---|---:|---|---|
| `google-bert/bert-base-uncased` (`86b5e093…`) | 12 layer, hidden 768, ≈110M | BooksCorpus + English Wikipedia; masked language modeling + NSP | Baseline BERT-base yang umum dan tokenizer uncased sesuai pilihan protokol teks. |
| `google/electra-base-discriminator` (`1ae76a97…`) | 12 layer, hidden 768, ≈110M | BooksCorpus + English Wikipedia; replaced-token detection | Menguji objective pretraining alternatif tanpa sengaja membandingkan model yang jauh lebih besar. |

ELECTRA dipilih alih-alih RoBERTa karena paper ELECTRA melaporkan perbandingan dengan BERT pada **ukuran model, data, dan compute yang sama**. RoBERTa-base dikeluarkan dari shortlist utama: ukuran backbone mirip, tetapi data dan recipe pretraining lebih besar/berbeda, sehingga kurang sesuai dengan tujuan menghindari keuntungan awal yang tidak setara. Selisih parameter tabel vocab tetap dicatat; angka final diverifikasi dari konfigurasi checkpoint saat load.

Interpretasi: hasil menguji representasi BERT vs ELECTRA di bawah budget downstream seragam; tidak membuktikan ELECTRA atau MLM selalu lebih baik untuk emosi.

### 4.2 Audio: wav2vec2-base vs HuBERT-base-LS960

| Checkpoint (revision terkunci) | Kapasitas | Sumber/tujuan pretraining | Alasan |
|---|---:|---|---|
| `facebook/wav2vec2-base` (`0b5b8e86…`) | 12 layer, hidden 768, ≈94M | LibriSpeech 960 jam; contrastive masked prediction | Self-supervised speech encoder base. |
| `facebook/hubert-base-ls960` (`dba3bb02…`) | 12 layer, hidden 768, ≈95M | LibriSpeech 960 jam; masked hidden-unit prediction | Pasangan berukuran sama yang mengubah objective, bukan skala jam pretraining. |

WavLM-base-plus **tidak** masuk shortlist utama walaupun jumlah parameternya mirip: pretraining sekitar 94 ribu jam berbeda jauh dari LibriSpeech 960 jam. Perbandingan ukuran saja tidak meniadakan keuntungan dari pengalaman data pretraining yang jauh lebih banyak. WavLM hanya layak menjadi referensi terpisah dengan label *large-pretraining checkpoint*, bukan anggota pasangan terkontrol.

Waveform dipertahankan pada panjang aslinya dengan padding dinamis per batch dan attention mask diteruskan ke encoder. Tidak ada truncation paksa 10 detik; hanya diterapkan batas pengaman maksimum 20 detik (`320.000` sampel pada 16 kHz) untuk mencegah kehabisan VRAM pada klip outlier ekstrem saat fine-tuning. Sampling rate ialah 16 kHz mono PCM16 sesuai validasi pipeline.

### 4.3 Visual: ConvNeXt-Tiny vs Swin-Tiny vs DeiT-Small

| Checkpoint (revision terkunci) | Parameter | GMAC / input | Pretraining |
|---|---:|---|---|
| `timm/convnext_tiny.fb_in1k` (`b43a6303…`) | ≈28,6M | ≈4,5 / 224×224 | ImageNet-1K |
| `timm/swin_tiny_patch4_window7_224.ms_in1k` (`4cc3a727…`) | ≈28,5M | ≈4,5 / 224×224 | ImageNet-1K |
| `timm/deit_small_patch16_224.fb_in1k` (`91327a9c…`) | ≈22,1M | ≈4,6 / 224×224 | ImageNet-1K; non-distilled |

Ketiganya berada pada compute visual yang hampir sama dan dilatih pada sumber data ImageNet-1K, tetapi mewakili bias arsitektur berbeda: CNN modern, hierarchical/window attention, dan global patch attention. DeiT yang dipakai adalah **non-distilled** agar tidak membawa teacher tambahan. EfficientNet-B5 dikeluarkan karena input/compute lebih besar (448–456 px, sekitar 9,6–9,9G) dan checkpoint yang dirujuk memakai ImageNet-12K pretraining. RegNetY-6.4GF dipertimbangkan sebagai peer parameter untuk B5, lalu dikeluarkan bersama B5.

ResNet50 sempat menjadi kandidat. Ia diganti dengan DeiT-Small agar trio akhir tetap berada pada compute/input 224² yang hampir sama, tetapi mencakup tiga keluarga arsitektur modern yang berbeda. Ini bukan klaim ResNet50 lebih buruk; ia dapat dijalankan sebagai baseline tambahan bila ada budget, bukan bagian dari shortlist utama yang sudah dikunci.

Semua face crops yang masuk encoder berukuran 224×224; maksimum 16 frame dipilih merata dari video crop wajah yang tersedia. Checkpoint visual memakai ImageNet normalization dari konfigurasi model. Input model dan preprocessing dicatat pada `run_meta.json`.

Sumber data pretraining visual sama, tetapi jumlah epoch, augmentation, optimizer, dan recipe checkpoint tidak sepenuhnya identik. Karena itu hasil visual tetap merupakan perbandingan *transfer checkpoint*, bukan klaim efek arsitektur murni. Untuk kontrol kausal penuh semua model harus dilatih ulang dengan data, jumlah update, dan recipe yang sama.

## 5. Representasi temporal dan head klasifikasi

Label tersedia pada level klip/ujaran, bukan frame atau token individual. Karena itu semua kandidat menghasilkan satu representasi per klip:

- teks: *attention-masked mean pooling* atas seluruh token non-padding pada `last_hidden_state` (dipilih menggantikan `[CLS]` karena ELECTRA tidak dilatih dengan objektif *Next Sentence Prediction* pada `[CLS]`, sehingga *mean pooling* memberikan perbandingan yang adil terhadap BERT);
- audio: mean dan standard deviation tersembunyi sepanjang frame audio valid;
- visual: mean dan standard deviation embedding dari frame wajah valid.

Tahap A membekukan encoder sebagai *baseline* representasi frozen. Embedding di-cache lalu diberikan ke head yang sama bentuknya untuk semua kandidat: `LayerNorm → Dropout(0.15) → Linear(6)`. Loss adalah weighted cross-entropy berdasarkan frekuensi kelas pada train fold; peringkat Tahap A dicatat di `screen_metrics.csv` menggunakan macro-F1 validation. Grid kecil yang sama dalam satu modalitas: learning rate `[1e-3, 3e-4]`, weight decay `[0, 0.01]`; tiga seed; maksimum 12 epoch dengan patience 2. Cache memuat clip IDs dan embedding, bukan label prediksi; fingerprint mencakup model revision dan hash split.

Tahap B menjalankan fine-tuning pada **seluruh kandidat** (2 kandidat untuk teks dan audio; 3 kandidat untuk visual) di setiap outer fold dengan tiga seed, sehingga tidak ada kandidat yang tersingkir secara prematur oleh skor *frozen probe* Tahap A. Fine-tuning memakai maksimum enam epoch dengan AdamW, **linear warmup 10% total optimizer steps + cosine decay**, head LR 10× encoder LR, weight decay 0.01, gradient clipping 1.0, AMP FP16 pada CUDA, gradient checkpointing bila tersedia, early stopping validation (`patience = 2`), serta *effective batch size* yang memadai (teks `8×2=16`, audio `2×8=16`, visual `2×8=16` dengan `frame_chunk=8`). Model/epoch terbaik ditentukan dari validation. Outer-test dihitung untuk setiap kandidat pada tiap fold setelah checkpoint terbaik terkunci; prediksi tiga seed dirata-ratakan. Satu encoder pemenang per modalitas untuk fusion dipilih dari rata-rata validation Tahap B lintas 5 outer fold.

Protokol ini bukan LoRA: Tahap B membuka parameter encoder. Setiap modality notebook hanya memuat satu checkpoint pada satu waktu. Total parameter tiga modalitas tidak berada serentak di VRAM laptop.

## 6. Output dan interpretasi

Setiap run menghasilkan folder lokal terpisah di `training/encoder_search_results/<modality>/<run_id>/`:

- `screen_metrics.csv`: seluruh skor frozen-head pada inner validation;
- `finetune_metrics.csv`: seluruh skor validation tahap B untuk semua kandidat dan seed;
- `fold_metrics.csv`: satu outer-test score untuk setiap kandidat pada tiap fold;
- `oof_predictions.csv`: prediksi outer-test per klip primary untuk setiap kandidat;
- `run_meta.json`: hash input, checkpoint revisions, seed, config, device, versi torch, dan `selected_encoder` berdasarkan rata-rata validation Tahap B lintas fold;
- `summary.md`: ringkasan skor validation & outer-test per kandidat serta encoder terpilih.

Kontrak kolom utama:

```text
fold_metrics.csv:
modality, model, stage, outer_fold, seed, config_id, macro_f1, accuracy,
n_train, n_val, n_test, params_m, gmac, input_size, pretrained_from, train_seconds

oof_predictions.csv:
clip_id, model, outer_fold, seed, prob_0, prob_1, prob_2, prob_3, prob_4, prob_5, pred
```

Angka mean ± SD dihitung antar outer fold dan bukan confidence interval statistik penuh. Prediksi OOF diperlukan untuk analisis kesalahan/fusion berikutnya. Jangan memilih encoder/fusion dari kolom outer-test lalu memakai skor seleksi yang sama sebagai estimasi performa final.

## 7. Validitas, keterbatasan, dan sumber daya

1. **Film vs aktor.** Split group dijamin pada level film. `actor_key` hilang pada 364 klip, sehingga generalisasi lintas aktor tidak bisa dijamin.
2. **Wajah dominan.** Crop yang tersedia berasal dari pipeline wajah dominan pada 5 fps; salah pilih wajah, occlusion, pose, dan frame yang tidak informatif tetap menjadi batasan. Jangan klaim deteksi micro-expression hanya dari resolusi model.
3. **Kelas minoritas.** `jijik` hanya 76 contoh dan tidak masuk hasil utama enam kelas. Macro-F1 dipilih agar kelas tidak seimbang tidak tenggelam oleh kelas netral yang paling banyak.
4. **Pretraining.** Korpus pretraining dan revision ditulis eksplisit. Overlap film/aktor pada checkpoint publik bukan sasaran task ini; challenger yang dilatih khusus emosi seperti EmotiEffLib tidak dimasukkan sebelum audit overlap AFEW/AffectNet/film.
5. **Recipe visual.** Sumber ImageNet-1K dan anggaran GMAC disamakan semaksimal mungkin, tetapi update/recipe checkpoint tetap berbeda.
6. **GPU/VRAM.** Laptop pelatihan ditargetkan sekitar 8 GB. Batch dapat disesuaikan hanya jika OOM dan nilai aktual wajib dicatat. Mesin kerja lokal yang diperiksa memiliki RTX 4050 Laptop 6 GiB; run penuh belum dieksekusi pada mesin itu. Aktivasi (16 frame atau waveform) menentukan memori, bukan jumlah parameter saja.
7. **Reproduksibilitas lintas laptop.** Gunakan commit Git/notebook yang sama, hash prepared data yang sama, revision checkpoint terpin, seed yang sama, dan versi library/device yang dicatat. Dataset media dan result cache tidak masuk Git.

## 8. Rangkaian eksperimen setelah pencarian

1. Gabungkan tiga folder hasil dengan hash split yang cocok.
2. Pilih encoder final per modalitas dari validation, bukan outer-test.
3. Bekukan keputusan encoder sebelum membuka tuning fusion.
4. Tuning head/fusion dilakukan pada inner validation dengan kandidat fusion yang ditetapkan sebelum outer-test dinilai.
5. Laporkan outer-test sebagai estimasi prosedur seleksi; analisis 7-kelas `jijik` tetap sekunder.

## 9. Referensi

1. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL-HLT. https://arxiv.org/abs/1810.04805
2. Clark, K. et al. (2020). *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*. ICLR. https://arxiv.org/abs/2003.10555
3. Baevski, A. et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS. https://arxiv.org/abs/2006.11477
4. Hsu, W.-N. et al. (2021). *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*. IEEE/ACM TASLP. https://arxiv.org/abs/2106.07447
5. Liu, Z. et al. (2022). *A ConvNet for the 2020s*. CVPR. https://arxiv.org/abs/2201.03545
6. Liu, Z. et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV. https://arxiv.org/abs/2103.14030
7. Touvron, H. et al. (2021). *Training data-efficient image transformers & distillation through attention*. ICML. https://arxiv.org/abs/2012.12877
8. Cawley, G. C. & Talbot, N. L. C. (2010). *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. JMLR, 11, 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
9. Varma, S. & Simon, R. (2006). *Bias in error estimation when using cross-validation for model selection*. BMC Bioinformatics, 7, 91. https://doi.org/10.1186/1471-2105-7-91
10. Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks*. https://arxiv.org/abs/2103.03098
11. Sokolova, M. & Lapalme, G. (2009). *A systematic analysis of performance measures for classification tasks*. Information Processing & Management, 45(4), 427–437. https://doi.org/10.1016/j.ipm.2009.03.002
12. Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML. https://arxiv.org/abs/1905.11946
13. Radosavovic, I. et al. (2020). *Designing Network Design Spaces*. CVPR. https://arxiv.org/abs/2003.13678
14. Model cards dan exact immutable revisions dicatat di `training/encoder_search.py`; ini mengidentifikasi bobot yang benar-benar diload, selain paper yang mendeskripsikan arsitektur/objective.
