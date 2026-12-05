# Serah-terima OOF — Modalitas Visual

Dokumen ini untuk **penguji unimodal visual**. Tujuannya satu: memastikan file yang kamu kirim ke pelatih fusion memakai bentuk dan basis yang sama dengan dua modalitas lain, sehingga angkanya bisa dibandingkan.

Jangan mengirim apa pun sebelum semua item di bagian 4 lulus.

## 1. Yang diserahkan

```text
fusion_input/
├── visual/
│   ├── oof_predictions.csv          # WAJIB: 4.412 baris, satu per klip
│   └── oof_unify_report.json        # output skrip, sertakan sebagai bukti
├── folds.csv                        # salinan apa adanya, jangan regenerate
├── prepare_meta.json                # salinan apa adanya
├── label_map.json
└── unimodal_baseline.csv            # baris visual setelah standardisasi
```

Model yang diserahkan: **`clip-vit-b16`** (`openai/clip-vit-base-patch16`, revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`).

## 2. Skema `oof_predictions.csv` yang wajib dipatuhi

| Kolom | Aturan |
|---|---|
| `clip_id` | 4.412 nilai unik; hanya klip `include_primary`, **tanpa** `jijik` |
| `outer_fold` | 0–4, yaitu fold tempat klip itu menjadi test |
| `prob_0` … `prob_5` | urut `senang, sedih, marah, takut, netral, terkejut`; tiap baris berjumlah 1 |
| `pred` | `argmax` dari `prob_*` |
| `true_label` | indeks 0–5 |
| `seed_basis` | `mean_of_42_123_2026` |

Satu baris per klip, **bukan** per seed. Penggabungan seed dilakukan olehmu, bukan oleh pelatih fusion.

## 3. Cara membakukan

Simpan seluruh OOF per seed di satu folder, lalu jalankan:

```bash
uv run --project dataset-maker --extra stats python training/tools/unify_oof.py \
  --modality visual \
  --inputs oof_seed42.csv oof_seed123.csv oof_seed2026.csv \
  --output fusion_input/visual/oof_predictions.csv \
  --expect-macro-f1 0.3534
```

Kalau filenya sudah berupa satu file agregat (tanpa kolom `seed`), cukup berikan satu input. Skrip akan menolak file yang tidak punya 3 seed lengkap per klip, probabilitas yang tidak berjumlah 1, atau klip yang hilang.

## 4. Checklist sebelum kirim

| # | Cek | Nilai acuan |
|---|---|---|
| 1 | `sha256(folds.csv)` == `prepare_meta.json` | sama persis |
| 2 | Jumlah baris | 4.412 |
| 3 | `clip_id` unik | ya |
| 4 | `outer_fold` | {0,1,2,3,4} |
| 5 | Setiap fold punya 6 kelas | ya |
| 6 | `seed_basis` | `mean_of_42_123_2026` |
| 7 | Macro-F1 hasil hitung ulang | **0,3534** (toleransi 0,005) |
| 8 | Weighted-F1 / accuracy | 0,4147 / 0,4238 |

Visual sudah memakai basis 3-seed ensemble, jadi angka acuan di atas tidak berubah. Ini format rujukan untuk dua modalitas lain.

## 5. Yang TIDAK dikirim

- Checkpoint `.pt` (4,81 GiB). Fusion level probabilitas tidak membutuhkannya. Kalau pelatih fusion minta fitur embedding, itu paket terpisah dan harus disepakati dulu.
- Media `dataset-final/`.
- Notebook eksperimen dan file metrik mentah per run. Cukup `oof_unify_report.json`.

## 6. Catatan khusus visual

1. Angka `0,3534` adalah **ensemble 3 seed**, bukan satu model tunggal. Ini harus tertulis di `unimodal_baseline.csv` supaya tidak dibandingkan dengan single-seed milik modalitas lain.
2. Jangan kirim angka per fold terbaik (fold 4 = 0,3920) sebagai representasi. Yang dilaporkan mean ± std lima fold: `0,3376 ± 0,0435`.
3. Selisih `takut` dan `netral` terhadap runner-up hanya 0,004 dan 0,001. Dalam laporan, sebut "unggul di 4 kelas, seri di 2", bukan "menang 6/6".
4. `farl-vit-b16` tetap disertakan di lampiran sebagai eksperimen terkontrol (arsitektur dan resep identik, beda data pretraining). Jangan dihapus.

## 7. Pesan serah-terima (salin apa adanya)

> Paket visual siap di `fusion_input/visual/`. Isi: `oof_predictions.csv` (4.412 baris, satu per klip, basis rata-rata 3 seed) dan `oof_unify_report.json`.
>
> Model: `clip-vit-b16` rev `57c2164`. Encoder dibekukan; tidak ada fine-tuning setelah OOF dibuat. Rekomputasi macro-F1 dari `prob_*` harus menghasilkan 0,3534 ± 0,005. Kalau tidak cocok, jangan dipakai — lapor ke saya.
>
> Basis ini **ensemble 3 seed**, jadi pembandingnya harus diperlakukan sama.
