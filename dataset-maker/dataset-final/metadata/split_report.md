# Laporan pembagian data

- dibuat: 2026-11-25T21:18:33+00:00
- config `bfdbe7ad5c5b6672…`
- klip: 3300 · kelas: 7
- target: train 70% · val 15% · test 15%
- seed: 42 · jumlah seed diuji: 3

## Ringkasan varian

| Varian | train | val | test | Film bocor | Aktor bocor |
|---|---|---|---|---|---|
| A acak per ujaran | 70% | 15% | 15% | 22/22 | 67/233 |
| B per film | 68% | 16% | 16% | 0/22 | 2/233 |
| C per aktor | 70% | 15% | 15% | 22/22 | 0/233 |

Varian A memang membocorkan film dan aktor; itu gunanya pembanding. Pada B, film tidak boleh bocor. Pada C, aktor tidak boleh bocor.

## Sebaran kelas

**A acak per ujaran**

| Kelas | train | val | test |
|---|---|---|---|
| senang | 420 | 90 | 90 |
| sedih | 337 | 72 | 72 |
| marah | 394 | 84 | 85 |
| takut | 409 | 88 | 87 |
| netral | 420 | 90 | 90 |
| terkejut | 277 | 59 | 60 |
| jijik | 53 | 11 | 12 |

**B per film**

| Kelas | train | val | test |
|---|---|---|---|
| senang | 405 | 72 | 123 |
| sedih | 269 | 89 | 123 |
| marah | 352 | 141 | 70 |
| takut | 458 | 86 | 40 |
| netral | 435 | 79 | 86 |
| terkejut | 274 | 58 | 64 |
| jijik | 51 | 4 | 21 |

**C per aktor**

| Kelas | train | val | test |
|---|---|---|---|
| senang | 425 | 103 | 72 |
| sedih | 362 | 74 | 45 |
| marah | 324 | 102 | 137 |
| takut | 403 | 85 | 96 |
| netral | 440 | 75 | 85 |
| terkejut | 292 | 46 | 58 |
| jijik | 64 | 10 | 2 |

## Stabilitas varian A

Porsi train pada 3 seed: 70.0%–70.0% (target 70%).

## Aktor

`actor_label` terisi untuk 260 dari 260 klaster.
