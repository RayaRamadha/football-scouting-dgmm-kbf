"""Konfigurasi terpusat proyek (sesuai proposal TA, Bab III)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 42

# ---------------------------------------------------------------- Data
RAW_PATH = ROOT / "data" / "raw" / "fc26.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "players_clean.pkl"

# Kelompok posisi berdasarkan posisi utama (kode pertama pada player_positions).
# Aturan ini buatan penulis (paper Soto-Valero 2017 hanya menyebut 4 peran, tanpa pemetaan kode).
# Hanya 12 kode yang muncul sebagai posisi utama di FC26; validasinya ada di 01_eda.ipynb bagian 4.
# Varian 5 grup (LW/RW/LM/RM dipisah sebagai "Winger") sudah diuji dan TIDAK lebih baik: tetap 4 grup.
POSITION_GROUPS = {
    "Forward":    ["ST", "LW", "RW"],
    "Midfielder": ["CM", "CDM", "CAM", "LM", "RM"],
    "Defender":   ["CB", "LB", "RB"],
    "GK":         ["GK"],
}
POSITION_ORDER = ["Forward", "Midfielder", "Defender", "GK"]

# Pra-pemrosesan
FREE_AGENT_LABEL = "Free Agent"
NO_LEAGUE_LABEL = "Tanpa Liga"
MIN_VALUE_EUR = 0          # value_eur <= nilai ini dianggap "tidak tersedia"
# Perlakuan pemain dengan value_eur tidak tersedia:
#   "impute": dipertahankan, nilai diestimasi (regresi log-linear) dan diberi flag value_imputed
#   "drop"  : dibuang (perilaku versi sebelumnya, 109 pemain)
ZERO_VALUE_POLICY = "impute"

# ---------------------------------------------------------------- DGMM (diisi pada tahap berikutnya)
K1_CANDIDATES = [3, 4, 5]
K2 = 2
R1, R2 = 10, 5                    # p = 29 (non-GK): p > r1 > r2
GK_R1, GK_R2 = 4, 2               # GK hanya memakai 6 atribut goalkeeping (p = 6)
SILHOUETTE_MAX_SAMPLES = 2000
LEVEL_ADJUST = True               # buang komponen "level kemampuan" (lihat src/clustering.py)
MIN_CLUSTER_ABS = 50              # klaster lebih kecil dari max(ABS, FRAC x N) digabung
MIN_CLUSTER_FRAC = 0.02
CACHE_DIR = ROOT / "cache"
CLUSTERS_PATH = CACHE_DIR / "clusters.pkl"
MODELS_DIR = CACHE_DIR / "models"
TABLES_DIR = ROOT / "outputs" / "tables"
# Pembagian latih/uji (dilakukan di tahap pemodelan, notebook 03; stratifikasi menurut posisi utama)
TEST_SIZE = 0.2
SPLIT_SEED = SEED
SEM_SAMPLES = 5
MAX_ITER = 200
TOL = 1e-4

# ---------------------------------------------------------------- KBF
VALUE_RELAX_PCT = 0.10
VALUE_RELAX_ROUNDS = 5
AGE_RELAX_YEARS = 1
AGE_RELAX_ROUNDS = 5
TOP_N_OPTIONS = [3, 5, 7, 10]

# ---------------------------------------------------------------- Similarity
# "centered": Z-score per posisi (kosinus terpusat, sesuai Persamaan 3.7 proposal)
# "relative": profil relatif tanpa level (hanya gaya, kualitas diabaikan)
# "raw"     : nilai atribut mentah tanpa pemusatan (pembanding, Persamaan 3.6)
SIM_MODE = "centered"
SIM_MODES = ["centered", "relative", "raw"]

# Nilai awal kriteria bila pengguna tidak mengisi (sama dengan nilai awal slider web)
DEFAULT_AGE_MARGIN = 3            # batas usia awal = usia target + 3
DEFAULT_VALUE_FACTOR = 1.2        # batas nilai awal = 1,2 x nilai pasar target
SEARCH_LIMIT = 8
SEARCH_MIN_CHARS = 2
