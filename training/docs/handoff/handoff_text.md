# Serah-terima OOF — Modalitas Teks

Dokumen ini untuk **penguji unimodal teks**. Tujuan: menyamakan bentuk dan basis OOF dengan dua modalitas lain sebelum dikirim ke pelatih fusion.

Ada satu hal yang **wajib dibereskan lebih dulu**: dua dokumen teks yang ada sekarang menyebut dasar pemilihan model yang berbeda (puncak skor test vs rerata validation). Selama itu belum konsisten, paket teks belum boleh dikirim.

## 1. Yang diserahkan

```text
fusion_input/
├── text/
│   ├── oof_predictions.csv          # WAJIB: 4.412 baris, satu per klip
│   └── oof_unify_report.json
├── folds.csv
├── prepare_meta.json
├── label_map.json
└── unimodal_baseline.csv
```

Model: **`distilroberta`** (`distilbert/distilroberta-base`). Commit hash checkpoint **belum tercatat** di dokumen mana pun — lengkapi dulu, karena tanpa itu hasilnya tidak bisa direproduksi.

## 2. Skema `oof_predictions.csv`

| Kolom | Aturan |
|---|---|
| `clip_id` | 4.412 unik; hanya `include_primary`, tanpa `jijik` |
| `outer_fold` | 0–4 |
| `prob_0` … `prob_5` | urut `senang, sedih, marah, takut, netral, terkejut`; jumlah 1 per baris |
| `pred` | `argmax` |
| `true_label` | 0–5 |
| `seed_basis` | `mean_of_42_123_2026` |

## 3. Dua pekerjaan sebelum standardisasi

**3a. Perbaiki dasar seleksi.** Pakai satu aturan saja:

> Model dan checkpoint dipilih dari **validation macro-F1**. Outer-test hanya dibaca sekali, setelah pilihan dikunci.

Hapus kalimat "dipilih karena macro F1 tertinggi di test set" dari `JustifikasiPerformaModel.md`. Kalimat itu cukup untuk menggugurkan seluruh klaim nested.

**3b. Ganti basis OOF.** Hasil sekarang memakai seed terbaik per fold (OOF `0,3024`). Ganti ke rata-rata 3 seed:

```bash
uv run --project dataset-maker --extra stats python training/tools/unify_oof.py \
  --modality text \
  --inputs oof_seed42.csv oof_seed123.csv oof_seed2026.csv \
  --output fusion_input/text/oof_predictions.csv
```

Jangan pakai `--expect-macro-f1 0.3024`; angka itu dari basis lama.

## 4. Checklist sebelum kirim

| # | Cek | Nilai acuan |
|---|---|---|
| 1 | `sha256(folds.csv)` == `prepare_meta.json` | sama persis |
| 2 | Jumlah baris | 4.412 |
| 3 | `clip_id` unik, tiap klip punya 3 seed | ya |
| 4 | Setiap fold 6 kelas | ya |
| 5 | `seed_basis` | `mean_of_42_123_2026` |
| 6 | Commit checkpoint teks tercatat | ya |
| 7 | Tidak ada kalimat "dipilih dari skor test" | ya |
| 8 | Macro-F1 baru | dilaporkan apa adanya |

## 5. Yang TIDAK dikirim

- Checkpoint model (5 folder fold × 3 seed).
- Notebook eksperimen dan plot.

## 6. Catatan khusus teks

1. **Rerata DistilBERT (0,2976) sedikit di atas DistilRoBERTa (0,2956).** Pemilihan DistilRoBERTa harus dijelaskan sebagai *kelengkapan checkpoint dan reproduktifitas*, bukan performa. Tulis eksplisit di dokumen.
2. Empat model teks berada pada 66–82M dan 6 layer. Perbandingannya adalah **resep distilasi pada ukuran setara**, bukan arsitektur. Hasilnya seri; itu temuan yang sah.
3. **DeBERTa-v3 jangan dihapus.** 15/15 run NaN karena checkpoint tersimpan fp16; penyebab dan perbaikannya sudah ditemukan. Simpan sebagai catatan reproduktifitas di lampiran, bukan dibuang.
4. Panjang token maksimum jauh di bawah 128, jadi tidak ada sampel terpotong. Sebutkan ini sebagai fakta yang diverifikasi, bukan asumsi.

## 7. Pesan serah-terima

> Paket teks siap di `fusion_input/text/`. Basis: rata-rata probabilitas 3 seed, 4.412 baris.
>
> Model: `distilroberta` rev `<isi commit hash>`. Encoder dibekukan setelah OOF dibuat.
>
> Dua catatan: (1) angka OOF berubah dari 0,3024 karena basis lama memakai seed terbaik per fold — pakai angka di `oof_unify_report.json`; (2) pemilihan DistilRoBERTa didasarkan pada kelengkapan checkpoint, bukan karena performanya tertinggi.
