# Sistem Rekomendasi Scouting Pemain Sepak Bola (DGMM + KBF)

Proposal Tugas Akhir, Raya Ramadha Fitroh, Sains Data, Telkom University.

## Instalasi
```
pip install -r requirements.txt
```
Letakkan `fc26.csv` di `data/raw/`.

## Urutan menjalankan (dari folder `notebooks/`)
| Notebook | Isi | Keluaran |
|---|---|---|
| `01_eda.ipynb` | EDA data mentah (tanpa hasil pra-pemrosesan) | grafik di notebook |
| `02_preprocessing.ipynb` | pra-pemrosesan, lalu validasi kelompok posisi dan uji ipsatisasi pada data bersih | `data/processed/players_clean.pkl` |
| `03_dgmm_training.ipynb` | pembagian latih/uji 80/20, lalu DGMM per posisi (dilatih pada data latih) | `cache/clusters.pkl`, `cache/models/`, `outputs/` |
| `04_kbf_similarity.ipynb` | KBF, relaksasi, kosinus | `outputs/tables/` |
| `05_evaluation.ipynb` | evaluasi mandiri khusus DGMM pada data uji: kewajaran Top-5, konsistensi tetangga, overfit/pemisahan/keyakinan/stabilitas, dan pemeriksaan pilihan k1 | `outputs/tables/eval_*.csv`, `outputs/figures/eval_*.png` |

Jalankan Jupyter dari folder `notebooks/` (notebook memakai `sys.path.insert(0, '..')`).
Catatan: pembagian 80/20 dilakukan di notebook 03 (tahap pemodelan), per kelompok posisi dan stratifikasi menurut posisi utama (`config.TEST_SIZE`, `config.SPLIT_SEED`). Standardisasi, pemilihan (k1, k2), dan pelatihan DGMM memakai data latih saja. Pemain uji diberi klaster lewat `predict_proba` model terlatih, sehingga `cache/clusters.pkl` tetap memuat semua pemain (kolom `split` menandai latih/uji). Data uji dipakai di notebook 05.
Jika dataset diganti, hapus `cache/` dan `data/processed/` lalu jalankan ulang.

## Struktur
- `config.py`: semua parameter.
- `src/`: logika inti (`preprocessing`, `features`, `dgmm`, `cluster_selection`, `clustering`, `kbf`, `similarity`, `recommender`, `evaluation`).
- `tests/`: `python -m pytest -q tests` (dari root proyek). Mencakup preprocessing, KBF, similarity, DGMM, klasterisasi, dan recommender (data sintetis, tanpa `fc26.csv`).
- `app/`: aplikasi web Flask (`python -m app.app` dari root proyek).
