# Serah-terima OOF — Modalitas Audio

Dokumen ini untuk **penguji unimodal audio**. Tujuan: menyamakan bentuk dan basis OOF dengan modalitas lain sebelum dikirim ke pelatih fusion.

Jangan mengirim apa pun sebelum bagian 4 lulus.

## 1. Yang diserahkan

```text
fusion_input/
├── audio/
│   ├── oof_predictions.csv          # WAJIB: 4.412 baris, satu per klip
│   └── oof_unify_report.json
├── folds.csv                        # salinan apa adanya, jangan regenerate
├── prepare_meta.json
├── label_map.json
└── unimodal_baseline.csv            # baris audio setelah standardisasi
```

Model: **`wavlm-base-plus`** (`microsoft/wavlm-base-plus`, revision `4c66d4806a428f2e922ccfa1a962776e232d487b`).

## 2. Skema `oof_predictions.csv`

| Kolom | Aturan |
|---|---|
| `clip_id` | 4.412 unik; hanya `include_primary`, tanpa `jijik` |
| `outer_fold` | 0–4 |
| `prob_0` … `prob_5` | urut `senang, sedih, marah, takut, netral, terkejut`; jumlah 1 per baris |
| `pred` | `argmax` |
| `true_label` | 0–5 |
| `seed_basis` | `mean_of_42_123_2026` |

## 3. Yang harus diubah dari hasil sekarang

Hasil audio sekarang memakai **seed terbaik per fold** (OOF Macro-F1 `0,2789`). Itu harus diganti menjadi **rata-rata probabilitas 3 seed**. Angka baru akan **berbeda** — dan angka baru itulah yang resmi.

```bash
uv run --project dataset-maker --extra stats python training/tools/unify_oof.py \
  --modality audio \
  --inputs oof_seed42.csv oof_seed123.csv oof_seed2026.csv \
  --output fusion_input/audio/oof_predictions.csv
```

Jangan pakai `--expect-macro-f1 0.2789`. Nilai itu berasal dari basis lama; skrip akan menolak dan itu benar. Jalankan tanpa acuan, catat angka baru, lalu masukkan ke `unimodal_baseline.csv`.

Kalau file per seed tidak lengkap, seed yang hilang harus dilatih ulang. Jangan menambal dengan menyalin seed lain.

## 4. Checklist sebelum kirim

| # | Cek | Nilai acuan |
|---|---|---|
| 1 | `sha256(folds.csv)` == `prepare_meta.json` | sama persis |
| 2 | Jumlah baris | 4.412 |
| 3 | `clip_id` unik | ya |
| 4 | Setiap klip punya 3 seed sebelum digabung | ya |
| 5 | `outer_fold` | {0,1,2,3,4}, tiap fold 6 kelas |
| 6 | `seed_basis` | `mean_of_42_123_2026` |
| 7 | Macro-F1 hasil hitung ulang | nilai baru, dilaporkan apa adanya |
| 8 | Angka lama 0,2789 | **tidak boleh dipakai lagi** di laporan |

## 5. Yang TIDAK dikirim

- Checkpoint `.pt` (1,76 GiB untuk 5 fold). Tidak diperlukan untuk fusion level probabilitas.
- Media audio, notebook, dan CSV metrik per run.

## 6. Catatan khusus audio

1. Semua kandidat audio memakai **full fine-tuning**, berbeda dari visual yang memakai *partial unfreeze* + attention pooling. Karena itu perbandingan lintas modalitas tidak boleh diklaim setara resep; perbandingan yang sah hanya di dalam modalitas audio.
2. `wavlm-base-plus` menang karena **skala pretraining** (94 ribu jam vs 960 jam), bukan karena arsitektur. Kalimat klaimnya harus begitu.
3. Kalau nanti mau ditambahkan, `wavlm-base` (960 jam) adalah pasangan ablasi yang bersih: arsitektur dan parameter identik. Jangan digabung ke dalam rata-rata; dia pembanding, bukan kandidat.
4. Kelas `takut` (F1 0,1322) dan `terkejut` (0,1077) lemah via audio saja. Ini alasan fusion, dan harus dikutip apa adanya.

## 7. Pesan serah-terima

> Paket audio siap di `fusion_input/audio/`. Basis: rata-rata probabilitas 3 seed, 4.412 baris, satu per klip.
>
> Model: `wavlm-base-plus` rev `4c66d48`. Encoder dibekukan setelah OOF dibuat.
>
> Angka OOF berubah dari 0,2789 karena basis lama memakai seed terbaik per fold. Angka baru ada di `oof_unify_report.json` dan itulah yang dipakai sebagai pembanding. Jangan mengutip 0,2789 lagi.
