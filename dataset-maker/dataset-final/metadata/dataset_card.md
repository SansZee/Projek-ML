# Dataset card — emosi film multimodal

- dibuat: 2026-11-25T21:18:35+00:00
- config `bfdbe7ad5c5b6672…`
- klip terpilih: **3300**
- film: 22 · kelas: 7
- rata-rata kata per ujaran: 9.16

## Komposisi kelas

| Kelas | Klip | Porsi | Durasi rata-rata (s) | Keyakinan | Kesepakatan |
|---|---|---|---|---|---|
| senang | 600 | 18.2% | 3.68 | 3.73 | 0.99 |
| sedih | 481 | 14.6% | 3.39 | 3.73 | 0.99 |
| marah | 563 | 17.1% | 3.50 | 3.39 | 0.99 |
| takut | 584 | 17.7% | 3.47 | 3.32 | 0.99 |
| netral | 600 | 18.2% | 4.24 | 3.91 | 0.99 |
| terkejut | 396 | 12.0% | 3.12 | 3.65 | 0.98 |
| jijik | 76 | 2.3% | 3.71 | 3.43 | 0.99 |

Rasio kelas terbanyak : tersedikit = **7.895:1**. Dataset tidak seimbang; laporkan metrik per kelas, bukan hanya akurasi.

## Kontribusi film

| film_id | Judul | Klip | Porsi | Kelas |
|---|---|---|---|---|
| ABT13 | About Time | 218 | 6.6% | 7 |
| ESS04 | Eternal Sunshine of the Spotless Mind | 264 | 8.0% | 7 |
| FDS09 | 500 Days of Summer | 210 | 6.4% | 7 |
| GBH14 | The Grand Budapest Hotel | 116 | 3.5% | 7 |
| GTO17 | Get Out | 250 | 7.6% | 7 |
| HRD18 | Hereditary | 180 | 5.5% | 7 |
| LMS06 | Little Miss Sunshine | 80 | 2.4% | 7 |
| MBS16 | Manchester by the Sea | 15 | 0.4% | 3 |
| MBY16 | Me Before You | 183 | 5.5% | 7 |
| MRS19 | Marriage Story | 109 | 3.3% | 7 |
| MSR90 | Misery | 271 | 8.2% | 7 |
| NCF07 | No Country for Old Men | 176 | 5.3% | 7 |
| NGC14 | Nightcrawler | 129 | 3.9% | 7 |
| NTB04 | The Notebook | 87 | 2.6% | 6 |
| OTT22 | A Man Called Otto | 82 | 2.5% | 6 |
| PBF12 | The Perks of Being a Wallflower | 57 | 1.7% | 7 |
| POH06 | The Pursuit of Happyness | 54 | 1.6% | 6 |
| PRS13 | Prisoners | 249 | 7.5% | 6 |
| SBD07 | Superbad | 128 | 3.9% | 7 |
| SHN80 | The Shining | 322 | 9.8% | 7 |
| SOR03 | School of Rock | 96 | 2.9% | 7 |
| TSR94 | The Shawshank Redemption | 24 | 0.7% | 6 |

## Media

- 3300 klip · 1292 MB total
- rata-rata video 0.24 MB · audio 113 KB · wajah 38 KB

## Split

**Varian A**

| Kelas | train | val | test |
|---|---|---|---|
| senang | 420 | 90 | 90 |
| sedih | 337 | 72 | 72 |
| marah | 394 | 84 | 85 |
| takut | 409 | 88 | 87 |
| netral | 420 | 90 | 90 |
| terkejut | 277 | 59 | 60 |
| jijik | 53 | 11 | 12 |
| total | 2310 | 494 | 496 |

**Varian B**

| Kelas | train | val | test |
|---|---|---|---|
| senang | 405 | 72 | 123 |
| sedih | 269 | 89 | 123 |
| marah | 352 | 141 | 70 |
| takut | 458 | 86 | 40 |
| netral | 435 | 79 | 86 |
| terkejut | 274 | 58 | 64 |
| jijik | 51 | 4 | 21 |
| total | 2244 | 529 | 527 |

**Varian C**

| Kelas | train | val | test |
|---|---|---|---|
| senang | 425 | 103 | 72 |
| sedih | 362 | 74 | 45 |
| marah | 324 | 102 | 137 |
| takut | 403 | 85 | 96 |
| netral | 440 | 75 | 85 |
| terkejut | 292 | 46 | 58 |
| jijik | 64 | 10 | 2 |
| total | 2310 | 495 | 495 |

Tiga varian dilaporkan bersama; selisih A→B dan A→C adalah ukuran kebocoran film dan aktor, bukan kesalahan implementasi.

## Kualitas label

| Status label | Ujaran |
|---|---|
| tunggal | 7714 |
| sepakat | 219 |
| adjudikasi | 160 |
| mayoritas | 17 |

`actor_label` terisi untuk 260 dari 260 klaster aktor.

## Keterbatasan

- Genre film pada versi ini masih terbatas, sehingga kelas **takut** dan **marah** jumlahnya jauh di bawah kelas lain. Angka per kelas harus dibaca dengan itu.
- Label dibuat empat anotator dengan gold set dan tukar silang; kappa ada di `agreement_report.md`, bukan di kartu ini.
- Aktor baru terkelompok per film. Kalau `actor_label` belum diisi, split C hanya mencegah kebocoran di dalam satu film.
- Klip diambil dari film berbahasa Inggris; aksen dan kualitas audio mengikuti sumbernya, bukan diseimbangkan.
- Tidak ada data demografis aktor. Dataset ini tidak untuk analisis bias yang membutuhkan atribut tersebut.
