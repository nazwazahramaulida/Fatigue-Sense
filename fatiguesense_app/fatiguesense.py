#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
 FatigueSense (AI-Fatigue)
 Prediksi sisa stamina pemain sepak bola (0–100%) dari metrik GPS tracker
 (mis. Catapult) menggunakan Machine Learning (regresi).
==============================================================================

ALUR PIPELINE
  1. Load data   : CSV / Excel hasil export tracker (1 baris = 1 pemain × 1 sesi)
  2. Preprocess  : samakan nama kolom, parsing durasi "hh:mm:ss", konversi angka,
                   buang nilai mustahil & duplikat, feature engineering, ACWR
  3. Label       : - kalau sudah punya label asli (mis. RPE)  → pakai itu
                   - kalau belum → label SINTETIS "stamina %" dari kombinasi
                     Player Load + Heart Rate + Distance (+ Accel/Decel)
  4. Training    : Pipeline [Imputer → Scaler → Regressor]
                   Random Forest vs XGBoost, dibandingkan dengan cross-validation
  5. Prediksi    : stamina 0–100% + status SIAP / PANTAU / ROTASI
                   → "stamina bar" di konsol + gambar PNG ala game

CARA PAKAI
  pip install pandas numpy scikit-learn matplotlib joblib openpyxl
  pip install xgboost        # opsional. Jika tidak terpasang, otomatis diganti
                             # HistGradientBoostingRegressor dari scikit-learn.

  python fatiguesense.py                               # mode DEMO (data dummy)
  python fatiguesense.py --data data_tim.csv           # dataset asli
  python fatiguesense.py --data data_tim.xlsx --model xgb --scaler minmax
  python fatiguesense.py --data data_tim.csv --predict-date 2026-10-25

OUTPUT (folder --outdir, default ./output)
  fatiguesense_model.joblib     model + daftar fitur (bisa dipakai ulang)
  prediksi_stamina_<tgl>.csv    tabel prediksi untuk tanggal yang dipilih
  stamina_board_<tgl>.png       visual stamina bar
  demo_dataset.csv              (mode demo) contoh format data mentah

YANG PERLU KAMU UBAH SAAT PAKAI DATA ASLI → cukup BAGIAN 1 (KONFIGURASI):
  - ID_COLUMNS & COLUMN_MAP : sesuaikan dengan nama header di file export-mu
  - NUMERIC_DURATION_UNIT   : satuan durasi kalau durasi berupa angka
  - REAL_LABEL_COLUMN       : isi jika sudah punya label asli (RPE, dsb.)

⚠ Baca catatan di BAGIAN 4 soal label sintetis sebelum mempresentasikan hasil.
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # supaya bisa jalan tanpa layar (server / Colab)
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


# =============================================================================
# BAGIAN 1 — KONFIGURASI  (ubah bagian ini saat memakai dataset asli)
# =============================================================================
RANDOM_STATE = 42

# Kolom identitas (BUKAN fitur model). Kiri = nama internal, kanan = nama header
# di file-mu. Isi None kalau kolom itu tidak ada.
ID_COLUMNS = {
    "player": "Player Name",
    "date": "Date",
    "session_type": "Session Type",   # mis. MD, MD-1, MD-2, MD+1 (opsional)
}
DATE_DAYFIRST = True  # True untuk format tanggal Indonesia: 25/10/2026

# Pemetaan 5 kategori fitur. Kiri = nama internal (JANGAN diubah),
# kanan = nama header persis seperti di file export-mu (BOLEH diubah).
# Pencocokan tidak peka huruf besar/kecil, spasi, dan beda tanda "–" vs "-".
COLUMN_MAP = {
    # 1) Beban Volume (Volume Load)
    "total_distance":      "Total Distance (m)",
    "total_duration":      "Total Duration",
    "player_load":         "Total Player Load",
    # 2) Intensitas & Lari Kecepatan Tinggi
    "hir_distance":        "HIR 18–24.51 Km/h (m)",
    "sprint_distance":     "SPRINT 24.52 km/h~ (m)",
    "total_18_plus":       "Total 18~ Km/h (m)",
    "max_velocity":        "Max Velocity (km/h)",
    # Diasumsikan = kecepatan tertinggi pemain itu di SEMUA sesi (personal best).
    # Kalau di datamu artinya lain, sesuaikan fitur "pct_max_velocity" di Bagian 3.
    "highest_all_session": "Highest Of All Session (km/h)",
    # 3) Stres Mekanis (frekuensi akselerasi/deselerasi > 3 m/s²)
    "accels":              "Accels >3m/s",
    "decels":              "Decels >3m/s",
    # 4) Beban Kardiovaskular (Heart Rate Band 4 & 5)
    "hr4_distance":        "Heart Rate Band 4 Total Distance (m)",
    "hr4_duration":        "Heart Rate Band 4 Total Duration",
    "hr5_distance":        "Heart Rate Band 5 Total Distance (m)",
    "hr5_duration":        "Heart Rate Band 5 Total Duration",
    # 5) Kepadatan Aktivitas & Rasio terhadap Match Day (MD)
    "dist_per_min":        "Distance /min",
    "dist_per_min_of_md":  "Distance /min Of-MD",
    "pct_distance_of_md":  "% Total Distance Of-MD",
    "pct_load_of_md":      "% Total Player Load Of-MD",
}

# Kolom berisi durasi. Format teks "hh:mm:ss" / "mm:ss" otomatis dikonversi ke MENIT.
DURATION_FEATURES = ["total_duration", "hr4_duration", "hr5_duration"]
# Kalau durasi di file berupa ANGKA, apa satuannya? "minutes" | "seconds" | "excel_days"
NUMERIC_DURATION_UNIT = "minutes"

# True jika angka di file memakai koma desimal (1.234,5). False untuk 1,234.5
DECIMAL_COMMA = False

# Batas nilai masuk akal. Di luar rentang → dianggap error sensor → NaN (lalu diimputasi).
VALID_RANGES = {
    "total_distance":      (0, 16_000),
    "total_duration":      (0, 180),     # menit
    "player_load":         (0, 2_000),
    "hir_distance":        (0, 3_000),
    "sprint_distance":     (0, 1_500),
    "total_18_plus":       (0, 4_000),
    "max_velocity":        (0, 40),      # >40 km/j hampir pasti glitch GPS
    "highest_all_session": (0, 40),
    "accels":              (0, 300),
    "decels":              (0, 300),
    "dist_per_min":        (0, 250),
}
MIN_SESSION_MINUTES = 10   # sesi < 10 menit (mis. hanya pemanasan) dibuang
MAX_MISSING_FRAC = 0.5     # baris dengan >50% fitur kosong dibuang

# ---- Label / target --------------------------------------------------------
# Jika sudah punya label asli, isi nama kolomnya (mis. "RPE"). None = pakai sintetis.
REAL_LABEL_COLUMN = None
# "rpe_cr10": skala Borg CR-10 (0–10) → stamina = 100 − RPE×10
# "percent" : kolom sudah berupa stamina 0–100
REAL_LABEL_TYPE = "rpe_cr10"

# Bobot komponen label sintetis (tidak harus berjumlah 1; akan dinormalisasi).
LABEL_WEIGHTS = {
    "player_load": 0.30,   # beban eksternal total (accelerometer)
    "heart_rate":  0.30,   # beban internal: waktu di HR band 4 & 5
    "distance":    0.25,   # total jarak + jarak kecepatan tinggi (>18 km/j)
    "mechanical":  0.15,   # accel + decel (set 0 jika ingin murni 3 komponen)
}
INDIVIDUAL_WEIGHT = 0.5  # 0 = beban dibandingkan ke seluruh tim; 1 = ke riwayat pemain itu sendiri
ACWR_PENALTY = 0.15      # tambahan kelelahan jika beban akut melonjak (0 = matikan)
ACWR_DANGER = 1.3        # ambang ACWR "zona risiko" (heuristik populer; masih diperdebatkan)
FATIGUE_GAMMA = 1.5      # >1: stamina turun lambat di beban sedang, anjlok di beban tinggi
MAX_DRAIN = 0.85         # beban terberat menyisakan ±15% stamina (1.0 = bisa sampai 0%)
LABEL_NOISE_STD = 3.0    # noise (poin %) agar label tidak 100% deterministik

# Ambang status untuk pelatih fisik
STATUS_THRESHOLDS = {"SIAP": 70, "PANTAU": 40}   # <40 → ROTASI

# ---- Kecepatan training ------------------------------------------------------
RF_N_ESTIMATORS = 400   # jumlah pohon Random Forest (lebih banyak = stabil, tapi lambat)
CV_FOLDS = 5            # jumlah fold cross-validation
PERM_REPEATS = 5        # pengulangan permutation importance

# Salinan default (dipakai generator data demo walau pemetaan kolom diubah aplikasi)
_DEFAULT_COLUMN_MAP = dict(COLUMN_MAP)
_DEFAULT_ID_COLUMNS = dict(ID_COLUMNS)

_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def format_tanggal(ts) -> str:
    """Timestamp → '11 Okt 2026'."""
    ts = pd.Timestamp(ts)
    return f"{ts.day} {_BULAN[ts.month - 1]} {ts.year}"


# =============================================================================
# BAGIAN 2 — LOAD & PEMBERSIHAN DATA
# =============================================================================
def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Baca CSV (delimiter , atau ; dideteksi otomatis) atau Excel (sheet pertama)."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=0)
    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")


def _norm_name(name) -> str:
    """Normalisasi nama kolom supaya 'HIR 18–24.51 Km/h (m)' == 'hir 18-24.51 km/h(m)'."""
    s = str(name).lower().replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", "", s)


def standardize_columns(raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Ganti nama header file → nama internal, dan buang kolom yang tidak dipakai."""
    wanted = {k: v for k, v in ID_COLUMNS.items() if v}
    wanted.update({k: v for k, v in COLUMN_MAP.items() if v})   # None = sengaja tidak dipakai
    if REAL_LABEL_COLUMN:
        wanted["real_label"] = REAL_LABEL_COLUMN

    lookup = {_norm_name(c): c for c in raw.columns}
    rename, missing = {}, []
    for internal, header in wanted.items():
        key = _norm_name(header)
        if key in lookup:
            rename[lookup[key]] = internal
        else:
            missing.append(header)

    if missing and verbose:
        print(f"  ⚠ {len(missing)} kolom tidak ditemukan (akan dilewati): {missing}")
    return raw.rename(columns=rename)[list(rename.values())].copy()


def _to_number(s: pd.Series) -> pd.Series:
    """Konversi teks → angka. Menangani '1,234', '85%', dan koma desimal (opsional)."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace("%", "", regex=False)
    if DECIMAL_COMMA:
        t = t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        t = t.str.replace(",", "", regex=False)
    return pd.to_numeric(t, errors="coerce").astype(float)


def parse_duration_to_minutes(s: pd.Series) -> pd.Series:
    """Konversi durasi ('01:32:10', '92:10', time object, atau angka) → menit (float)."""
    if pd.api.types.is_timedelta64_dtype(s):
        return s.dt.total_seconds() / 60
    factor = {"minutes": 1.0, "seconds": 1 / 60, "excel_days": 1440.0}[NUMERIC_DURATION_UNIT]
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float) * factor

    def one(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return np.nan
        if hasattr(v, "hour"):                       # datetime.time dari Excel
            return v.hour * 60 + v.minute + v.second / 60
        txt = str(v).strip().replace(",", ".")
        try:
            parts = [float(p) for p in txt.split(":")]
        except ValueError:
            return np.nan
        if len(parts) == 3:                          # hh:mm:ss
            return parts[0] * 60 + parts[1] + parts[2] / 60
        if len(parts) == 2:                          # mm:ss
            return parts[0] + parts[1] / 60
        return parts[0] * factor                     # angka polos dalam bentuk teks

    return s.map(one).astype(float)


def clean_data(raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Bersihkan data mentah tracker.

    TIPS data asli: export Catapult sering berisi baris per-DRILL/PERIOD selain
    baris total sesi. Pastikan hanya baris level-SESI yang masuk (filter dulu
    kolom seperti 'Period Name' / 'Split Name' sebelum memanggil fungsi ini).
    """
    df = standardize_columns(raw, verbose=verbose)
    n_awal = len(df)
    df = df.drop_duplicates()
    n_dup = n_awal - len(df)

    # Kolom identitas
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"], dayfirst=DATE_DAYFIRST,
                                    errors="coerce").dt.normalize()
    if "player" in df:
        df["player"] = df["player"].astype(str).str.strip()

    # Durasi → menit, sisanya → angka
    feat_cols = [c for c in COLUMN_MAP if c in df]
    for c in feat_cols:
        df[c] = parse_duration_to_minutes(df[c]) if c in DURATION_FEATURES else _to_number(df[c])
    if "real_label" in df:
        df["real_label"] = _to_number(df["real_label"])

    # Nilai mustahil (negatif / di luar rentang) → NaN
    n_invalid = 0
    for c in feat_cols:
        lo, hi = VALID_RANGES.get(c, (0, np.inf))
        bad = (df[c] < lo) | (df[c] > hi)
        n_invalid += int(bad.sum())
        df.loc[bad, c] = np.nan

    # Isi 'Total 18~' dari HIR + Sprint kalau kosong (definisinya memang penjumlahan)
    if {"total_18_plus", "hir_distance", "sprint_distance"} <= set(df.columns):
        df["total_18_plus"] = df["total_18_plus"].fillna(df["hir_distance"] + df["sprint_distance"])

    # Buang sesi terlalu pendek & baris yang terlalu banyak kosong
    n_before = len(df)
    if "total_duration" in df:
        df = df[~(df["total_duration"] < MIN_SESSION_MINUTES)]
    df = df[df[feat_cols].isna().mean(axis=1) <= MAX_MISSING_FRAC]
    n_dropped = n_before - len(df)

    sort_cols = [c for c in ("date", "player") if c in df]
    df = df.sort_values(sort_cols).reset_index(drop=True) if sort_cols else df.reset_index(drop=True)

    if verbose:
        print(f"  Baris awal: {n_awal} | duplikat dibuang: {n_dup} | "
              f"nilai tidak valid → NaN: {n_invalid} | baris dibuang: {n_dropped} | "
              f"baris akhir: {len(df)}")
    return df


# =============================================================================
# BAGIAN 3 — FEATURE ENGINEERING
# =============================================================================
ENGINEERED_FEATURES = [
    "load_per_min",       # Player Load per menit (intensitas eksternal)
    "hsr_per_min",        # jarak >18 km/j per menit
    "sprint_per_min",     # jarak sprint per menit
    "hsr_ratio",          # porsi jarak kecepatan tinggi dari total jarak
    "pct_max_velocity",   # Max Velocity sesi ini sebagai % personal best
    "acc_dec_total",      # total aksi akselerasi + deselerasi
    "acc_dec_per_min",    # kepadatan aksi mekanis
    "hr_high_duration",   # menit di HR band 4 + 5
    "hr_high_pct",        # % durasi sesi di HR band 4 + 5
    "hr5_share",          # porsi band 5 (paling berat) dari total band 4+5
    "acute_load_7d",      # rata-rata Player Load harian 7 hari terakhir
    "chronic_load_28d",   # rata-rata Player Load harian 28 hari terakhir
    "acwr",               # Acute:Chronic Workload Ratio (akumulasi kelelahan)
]


def _safe_div(a, b):
    return a / b.replace(0, np.nan)


def add_acwr(df: pd.DataFrame, load_col: str = "player_load") -> pd.DataFrame:
    """Tambah fitur beban akumulatif (butuh kolom player + date).

    Kelelahan bukan hanya dari 1 sesi, tapi juga tumpukan beban hari-hari
    sebelumnya. Hari tanpa data dianggap istirahat (beban 0).
    """
    if not {"player", "date", load_col} <= set(df.columns) or df["date"].isna().all():
        return df
    daily = df.dropna(subset=["date"]).groupby(["player", "date"])[load_col].sum()
    parts = []
    for player, s in daily.groupby(level="player"):
        s = s.droplevel("player").asfreq("D", fill_value=0.0)
        parts.append(pd.DataFrame({
            "player": player,
            "date": s.index,
            "acute_load_7d": s.rolling(7, min_periods=1).mean().to_numpy(),
            "chronic_load_28d": s.rolling(28, min_periods=14).mean().to_numpy(),
        }))
    acwr = pd.concat(parts, ignore_index=True)
    acwr["acwr"] = _safe_div(acwr["acute_load_7d"], acwr["chronic_load_28d"])
    df = df.drop(columns=[c for c in ("acute_load_7d", "chronic_load_28d", "acwr") if c in df])
    return df.merge(acwr, on=["player", "date"], how="left")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Buat fitur turunan. Fitur hanya dibuat kalau kolom sumbernya tersedia."""
    d = df.copy()
    has = lambda *cols: all(c in d.columns for c in cols)  # noqa: E731

    if has("total_duration"):
        dur = d["total_duration"]
        if has("player_load"):
            d["load_per_min"] = _safe_div(d["player_load"], dur)
        if has("total_18_plus"):
            d["hsr_per_min"] = _safe_div(d["total_18_plus"], dur)
        if has("sprint_distance"):
            d["sprint_per_min"] = _safe_div(d["sprint_distance"], dur)
    if has("total_18_plus", "total_distance"):
        d["hsr_ratio"] = _safe_div(d["total_18_plus"], d["total_distance"])
    if has("max_velocity", "highest_all_session"):
        d["pct_max_velocity"] = 100 * _safe_div(d["max_velocity"], d["highest_all_session"])
    if has("accels", "decels"):
        d["acc_dec_total"] = d["accels"] + d["decels"]
        if has("total_duration"):
            d["acc_dec_per_min"] = _safe_div(d["acc_dec_total"], d["total_duration"])
    if has("hr4_duration", "hr5_duration"):
        d["hr_high_duration"] = d["hr4_duration"] + d["hr5_duration"]
        d["hr5_share"] = _safe_div(d["hr5_duration"], d["hr_high_duration"])
        if has("total_duration"):
            d["hr_high_pct"] = 100 * _safe_div(d["hr_high_duration"], d["total_duration"])

    return add_acwr(d)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Daftar fitur input model = fitur asli + fitur turunan yang tersedia."""
    return [c for c in list(COLUMN_MAP) + ENGINEERED_FEATURES
            if c in df.columns and df[c].notna().any()]


def build_preprocessor(feature_cols: list[str], scaler: str = "standard") -> ColumnTransformer:
    """Imputasi + normalisasi fitur.

    - SimpleImputer(median): isi nilai kosong (mis. HR strap lepas) dengan median.
    - StandardScaler: z-score (mean 0, std 1)  |  MinMaxScaler: skala 0–1.
    Catatan: model berbasis pohon (RF/XGBoost) sebenarnya tidak terpengaruh skala;
    scaler tetap disertakan agar pipeline siap kalau kamu ganti ke model linear,
    SVR, atau neural network. Scaler di-fit HANYA pada data latih (anti-leakage)
    karena berada di dalam Pipeline.
    """
    scaler_obj = {"standard": StandardScaler(), "minmax": MinMaxScaler(),
                  "none": "passthrough"}[scaler]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", scaler_obj)])
    return ColumnTransformer([("num", numeric, feature_cols)], remainder="drop")


# =============================================================================
# BAGIAN 4 — LABEL / TARGET "STAMINA %"
# =============================================================================
# ⚠ CATATAN PENTING SOAL LABEL SINTETIS
# Label sintetis dihitung dari fitur yang SAMA dengan input model. Artinya model
# hanya belajar meniru rumus pembobotan di bawah, sehingga skor tinggi (R² ~0.9)
# di sini HANYA membuktikan pipeline-nya jalan — BUKAN bukti model bisa
# memprediksi kelelahan sungguhan. Untuk validasi ilmiah, ganti dengan label
# yang diukur terpisah dari GPS, misalnya:
#   - RPE (Borg CR-10) ~30 menit pasca-sesi  → REAL_LABEL_TYPE = "rpe_cr10"
#   - Wellness questionnaire (Hooper index) pagi berikutnya
#   - Penurunan tinggi lompatan CMJ, HRV pagi hari
# lalu isi REAL_LABEL_COLUMN di Bagian 1. Kode lain tidak perlu diubah.

def _pct_rank(df: pd.DataFrame, values: pd.Series, individual_weight: float) -> pd.Series:
    """Skor 0–1: seberapa berat nilai ini dibanding seluruh tim dan riwayat pemain sendiri."""
    score = values.rank(pct=True)
    if "player" in df.columns and individual_weight > 0:
        indiv = values.groupby(df["player"]).rank(pct=True)
        score = (1 - individual_weight) * score + individual_weight * indiv
    return score.fillna(0.5)  # data kosong → dianggap beban rata-rata


def _combine(df, parts: dict[str, float]) -> pd.Series | None:
    """Gabungkan beberapa kolom (berbobot) yang tersedia menjadi satu skor ranking."""
    avail = {c: w for c, w in parts.items() if c in df.columns}
    if not avail:
        return None
    total = sum(avail.values())
    return sum(w * _pct_rank(df, df[c], INDIVIDUAL_WEIGHT) for c, w in avail.items()) / total


def generate_synthetic_stamina(df: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.Series:
    """Buat label sementara 'stamina %' (100 = segar, 0 = habis) dari beban sesi.

    Langkah:
      1. Tiap komponen beban diubah ke skor 0–1 berbasis ranking persentil
         (gabungan relatif-tim & relatif-diri sendiri, lihat INDIVIDUAL_WEIGHT).
      2. Fatigue index = rata-rata berbobot komponen (LABEL_WEIGHTS).
      3. + penalti jika ACWR > ACWR_DANGER (lonjakan beban mingguan).
      4. Stamina = 100 × (1 − MAX_DRAIN × fatigue^γ) + noise, di-clip ke 0–100.
    """
    rng = np.random.default_rng(seed)
    components = {
        "player_load": _combine(df, {"player_load": 1.0}),
        # band 5 (>90% HRmax) diberi bobot 1.5× band 4 karena lebih melelahkan
        "heart_rate": (_pct_rank(df, df["hr4_duration"] + 1.5 * df["hr5_duration"], INDIVIDUAL_WEIGHT)
                       if {"hr4_duration", "hr5_duration"} <= set(df.columns) else None),
        "distance": _combine(df, {"total_distance": 0.6, "total_18_plus": 0.4}),
        "mechanical": _combine(df, {"acc_dec_total": 1.0}),
    }
    used = {k: w for k, w in LABEL_WEIGHTS.items() if w > 0 and components.get(k) is not None}
    if not used:
        raise ValueError("Tidak ada kolom yang cukup untuk membuat label sintetis.")
    print(f"  Komponen label sintetis: { {k: round(w / sum(used.values()), 2) for k, w in used.items()} }")

    fatigue = sum(w * components[k] for k, w in used.items()) / sum(used.values())

    if ACWR_PENALTY > 0 and "acwr" in df.columns:
        excess = ((df["acwr"] - ACWR_DANGER) / 0.5).clip(0, 1).fillna(0)
        fatigue = (fatigue + ACWR_PENALTY * excess).clip(0, 1)

    stamina = 100 * (1 - MAX_DRAIN * fatigue ** FATIGUE_GAMMA)
    stamina = stamina + rng.normal(0, LABEL_NOISE_STD, len(df))
    return stamina.clip(0, 100).round(1)


def build_target(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Pakai label asli jika ada, kalau tidak buat label sintetis."""
    if "real_label" in df.columns and df["real_label"].notna().any():
        if REAL_LABEL_TYPE == "rpe_cr10":
            y = (100 - df["real_label"].clip(0, 10) * 10).astype(float)
        else:
            y = df["real_label"].clip(0, 100).astype(float)
        return y, f"ASLI (kolom '{REAL_LABEL_COLUMN}', tipe {REAL_LABEL_TYPE})"
    return generate_synthetic_stamina(df), "SINTETIS (pembobotan komponen beban di atas)"


def stamina_status(pct: float) -> str:
    if pct >= STATUS_THRESHOLDS["SIAP"]:
        return "SIAP"
    if pct >= STATUS_THRESHOLDS["PANTAU"]:
        return "PANTAU"
    return "ROTASI"


# =============================================================================
# BAGIAN 5 — MODEL & TRAINING
# =============================================================================
def make_regressor(name: str):
    """'rf' = Random Forest, 'xgb' = XGBoost (fallback: HistGradientBoosting)."""
    if name == "rf":
        # Kuat untuk data tabular kecil-menengah, minim tuning, tahan outlier.
        return RandomForestRegressor(n_estimators=RF_N_ESTIMATORS, min_samples_leaf=3, max_features=0.5,
                                     n_jobs=-1, random_state=RANDOM_STATE)
    if name == "xgb":
        if HAS_XGB:
            # Boosting: biasanya sedikit lebih akurat, tapi lebih sensitif ke hyperparameter.
            return XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                                reg_lambda=1.0, objective="reg:squarederror",
                                n_jobs=-1, random_state=RANDOM_STATE)
        return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                             max_leaf_nodes=15, min_samples_leaf=10,
                                             l2_regularization=1.0, random_state=RANDOM_STATE)
    raise ValueError(f"Model tidak dikenal: {name}")


def model_label(name: str) -> str:
    if name == "rf":
        return "Random Forest"
    return "XGBoost" if HAS_XGB else "HistGradientBoosting (pengganti XGBoost)"


def build_pipeline(name: str, feature_cols: list[str], scaler: str) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(feature_cols, scaler)),
                     ("model", make_regressor(name))])


def split_train_test(df: pd.DataFrame, test_size: float = 0.2):
    """Pisahkan data latih/uji TANPA kebocoran.

    - Ada kolom tanggal → split berbasis WAKTU (latih di sesi lama, uji di sesi
      terbaru), paling mirip pemakaian nyata.
    - Tidak ada tanggal tapi ada pemain → split per pemain.
    - Tidak ada keduanya → split acak biasa.
    """
    if "date" in df.columns and df["date"].notna().all():
        dates = np.sort(df["date"].unique())
        cutoff = pd.Timestamp(dates[int(len(dates) * (1 - test_size))])
        mask = df["date"] < cutoff
        return df[mask], df[~mask], f"berbasis waktu (uji = sesi mulai {cutoff:%d-%m-%Y})"
    if "player" in df.columns:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
        tr, te = next(gss.split(df, groups=df["player"]))
        return df.iloc[tr], df.iloc[te], "per pemain (pemain uji tidak ada di data latih)"
    tr, te = train_test_split(df, test_size=test_size, random_state=RANDOM_STATE)
    return tr, te, "acak"


def train_and_evaluate(df: pd.DataFrame, feature_cols: list[str],
                       model_choice: str = "auto", scaler: str = "standard"):
    """Bandingkan model dengan CV, evaluasi di data uji, lalu latih ulang di semua data."""
    train_df, test_df, split_desc = split_train_test(df)
    X_tr, y_tr = train_df[feature_cols], train_df["stamina_target"]
    X_te, y_te = test_df[feature_cols], test_df["stamina_target"]
    print(f"  Split: {split_desc} | latih {len(train_df)} baris, uji {len(test_df)} baris")

    # CV dikelompokkan per TANGGAL agar sesi di hari yang sama tidak bocor antar fold
    group_col = "date" if "date" in train_df.columns else ("player" if "player" in train_df.columns else None)
    if group_col:
        groups = train_df[group_col]
        cv = GroupKFold(n_splits=min(CV_FOLDS, groups.nunique()))
    else:
        groups, cv = None, KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    candidates = ["rf", "xgb"] if model_choice == "auto" else [model_choice]
    rows = []
    for name in candidates:
        res = cross_validate(build_pipeline(name, feature_cols, scaler), X_tr, y_tr,
                             groups=groups, cv=cv,
                             scoring={"mae": "neg_mean_absolute_error",
                                      "rmse": "neg_root_mean_squared_error", "r2": "r2"})
        rows.append({"key": name, "Model": model_label(name),
                     "MAE": -res["test_mae"].mean(), "± MAE": res["test_mae"].std(),
                     "RMSE": -res["test_rmse"].mean(), "R²": res["test_r2"].mean()})
    cv_table = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    print("\n  Cross-validation (data latih):")
    print(cv_table.drop(columns="key").round(3).to_string(index=False))
    best = cv_table.loc[0, "key"]

    # Evaluasi akhir di data uji yang belum pernah dilihat
    pipe = build_pipeline(best, feature_cols, scaler).fit(X_tr, y_tr)
    pred = np.clip(pipe.predict(X_te), 0, 100)
    baseline = np.full(len(y_te), y_tr.mean())  # tebakan naif: selalu rata-rata
    status_agree = np.mean([stamina_status(a) == stamina_status(b) for a, b in zip(y_te, pred)])
    test_metrics = {
        "MAE": mean_absolute_error(y_te, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        "R2": r2_score(y_te, pred),
        "MAE_baseline": mean_absolute_error(y_te, baseline),
        "status_agreement": status_agree,
    }
    print(f"\n  Model terpilih: {model_label(best)}")
    print(f"  Data uji → MAE {test_metrics['MAE']:.2f} poin% | RMSE {test_metrics['RMSE']:.2f} | "
          f"R² {test_metrics['R2']:.3f}")
    print(f"  Pembanding naif (selalu rata-rata) → MAE {test_metrics['MAE_baseline']:.2f} poin%")
    print(f"  Kecocokan status SIAP/PANTAU/ROTASI: {status_agree:.1%}")

    # Fitur paling berpengaruh (permutation importance di data uji — lebih jujur
    # daripada feature_importances_ bawaan Random Forest)
    perm = permutation_importance(pipe, X_te, y_te, n_repeats=PERM_REPEATS, random_state=RANDOM_STATE,
                                  scoring="neg_mean_absolute_error")
    importance = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)
    print("\n  10 fitur terpenting (kenaikan MAE jika fitur diacak):")
    for f, v in importance.head(10).items():
        print(f"    {f:<22} {v:6.2f}")

    # Model final dilatih ulang di SEMUA data agar memakai informasi terbanyak
    final_pipe = build_pipeline(best, feature_cols, scaler).fit(df[feature_cols], df["stamina_target"])
    report = {"model": model_label(best), "cv": cv_table, "test": test_metrics,
              "importance": importance, "split": split_desc}
    return final_pipe, report


# =============================================================================
# BAGIAN 6 — PREDIKSI & VISUALISASI STAMINA BAR
# =============================================================================
def predict_stamina(bundle: dict, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prediksi stamina dari data mentah baru.

    Sertakan juga RIWAYAT ±4 minggu terakhir di raw_df (bukan hanya sesi hari ini)
    agar fitur ACWR bisa dihitung. Fitur yang tidak ada akan diisi median data latih.
    """
    df = engineer_features(clean_data(raw_df, verbose=False))
    X = df.reindex(columns=bundle["feature_cols"])
    df["stamina_pred"] = np.clip(bundle["pipeline"].predict(X), 0, 100).round(1)
    df["status"] = df["stamina_pred"].map(stamina_status)
    return df


def load_and_predict(model_path: str | Path, data_path: str | Path) -> pd.DataFrame:
    """Pakai model tersimpan untuk data baru, tanpa training ulang.

    Contoh (mis. di Jupyter/Colab):
        from fatiguesense import load_and_predict
        hasil = load_and_predict("output/fatiguesense_model.joblib", "sesi_minggu_ini.csv")
        hasil[["player", "date", "stamina_pred", "status"]]
    """
    bundle = joblib.load(model_path)
    return predict_stamina(bundle, load_raw_data(data_path))


STATUS_STYLE = {   # warna status + ikon, supaya status tidak dibaca dari warna saja
    "SIAP":   {"color": "#0ca30c", "icon": "✔"},
    "PANTAU": {"color": "#fab219", "icon": "!"},
    "ROTASI": {"color": "#d03b3b", "icon": "✖"},
}


def print_stamina_board(board: pd.DataFrame, width: int = 25) -> None:
    """Stamina bar versi teks di terminal (stamina terendah di atas = prioritas rotasi)."""
    for _, r in board.sort_values("stamina_pred").iterrows():
        filled = int(round(r["stamina_pred"] / 100 * width))
        bar = "█" * filled + "░" * (width - filled)
        mins = f"{r['total_duration']:.0f}'" if pd.notna(r.get("total_duration")) else ""
        print(f"  {str(r.get('player', '-')):<12} {bar} {r['stamina_pred']:5.1f}%  "
              f"{STATUS_STYLE[r['status']]['icon']} {r['status']:<7} {mins:>4}")


def plot_stamina_board(board: pd.DataFrame, path: str | Path, title: str, subtitle: str) -> None:
    """Gambar stamina bar ala game: tiap pemain 1 bar 0–100%, warna = status."""
    BG, INK, INK2, MUTED, TRACK = "#1a1a19", "#f0efec", "#c3c2b7", "#898781", "#2c2c2a"
    d = board.sort_values("stamina_pred").reset_index(drop=True)
    n = len(d)
    fig = plt.figure(figsize=(9, 1.5 + 0.38 * n), dpi=150, facecolor=BG)
    ax = fig.add_axes((0.17, 0.35 / (1.5 + 0.38 * n) + 0.02, 0.52,
                       (0.38 * n) / (1.5 + 0.38 * n) - 0.02), facecolor=BG)
    y = np.arange(n)

    ax.barh(y, 100, height=0.52, color=TRACK, zorder=1)                  # "wadah" bar
    ax.barh(y, d["stamina_pred"], height=0.52, zorder=2,
            color=[STATUS_STYLE[s]["color"] for s in d["status"]])        # isi stamina
    for x in STATUS_THRESHOLDS.values():                                   # takik ambang
        ax.axvline(x, color=BG, lw=1.6, zorder=3)
        ax.text(x, -0.75, f"{x}%", ha="center", va="bottom", color=MUTED, fontsize=8)

    left = mtransforms.blended_transform_factory(fig.transFigure, ax.transData)
    for i, r in d.iterrows():
        st = STATUS_STYLE[r["status"]]
        ax.text(0.155, i, str(r.get("player", i)), transform=left, ha="right",
                va="center", color=INK, fontsize=10)
        ax.text(103, i, f"{r['stamina_pred']:.0f}%", ha="left", va="center",
                color=INK, fontsize=10, fontweight="bold")
        ax.text(116, i, st["icon"], ha="center", va="center", color=st["color"],
                fontsize=10, fontweight="bold")
        ax.text(120, i, r["status"].capitalize(), ha="left", va="center", color=INK2, fontsize=9)
        if pd.notna(r.get("total_duration")):
            ax.text(140, i, f"{r['total_duration']:.0f} mnt", ha="left", va="center",
                    color=MUTED, fontsize=8.5)

    ax.set_xlim(0, 100)
    ax.set_ylim(n - 0.5, -0.9)   # stamina terendah di atas
    ax.axis("off")
    for t in ax.texts:
        t.set_clip_on(False)

    top = 1 - 0.25 / (1.5 + 0.38 * n)
    fig.text(0.03, top, title, color=INK, fontsize=13, fontweight="bold", va="top")
    fig.text(0.03, top - 0.32 / (1.5 + 0.38 * n), subtitle, color=MUTED, fontsize=9, va="top")
    fig.savefig(path, facecolor=BG, format="png")   # path boleh file atau BytesIO
    plt.close(fig)


# =============================================================================
# BAGIAN 7 — DATA DUMMY (untuk mencoba pipeline sebelum data asli siap)
# =============================================================================
def _fmt_hms(minutes) -> str | float:
    if pd.isna(minutes):
        return np.nan
    secs = int(round(minutes * 60))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def make_demo_dataset(n_players: int = 22, n_weeks: int = 10, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulasi export tracker: 1 match/minggu + 5 sesi latihan, lengkap dengan 'kotoran' data."""
    rng = np.random.default_rng(seed)
    players = [f"Pemain_{i:02d}" for i in range(1, n_players + 1)]
    fitness = rng.normal(1.0, 0.07, n_players)        # kapasitas fisik individu
    top_speed = rng.uniform(29.0, 34.5, n_players)    # kecepatan puncak individu
    hr_tend = rng.normal(1.0, 0.12, n_players)        # kecenderungan HR tinggi

    week = ["MD+1", "OFF", "MD-4", "MD-3", "MD-2", "MD-1", "MD"]
    # dist/min, porsi >18km/j, %vmax, accel per menit, porsi waktu HR band4+5, porsi band5
    profile = {"MD":   (112, .085, .95, .42, .38, .40), "MD-1": (68, .025, .80, .18, .10, .15),
               "MD-2": (82, .045, .86, .30, .20, .25),  "MD-3": (95, .070, .92, .50, .30, .33),
               "MD-4": (88, .050, .88, .40, .26, .30),  "MD+1": (55, .010, .65, .10, .05, .10)}
    rows = []
    start = pd.Timestamp("2026-08-03")
    for w in range(n_weeks):
        order = rng.permutation(n_players)
        starters, subs = set(order[:11]), set(order[11:16])
        for day, stype in enumerate(week):
            if stype == "OFF":
                continue
            date = start + pd.Timedelta(days=7 * w + day)
            dpm0, hsr0, vmax0, acc0, hr0, b50 = profile[stype]
            for i, p in enumerate(players):
                fresh = 1.0
                if stype == "MD":
                    if i in starters:
                        dur = rng.uniform(70, 97)
                    elif i in subs:
                        dur, fresh = rng.uniform(12, 35), 1.07
                    else:
                        continue
                else:
                    if rng.random() < 0.04:
                        continue  # absen latihan
                    dur = rng.uniform(55, 85) * (0.8 if stype in ("MD-1", "MD+1") else 1.0)
                dpm = dpm0 * fitness[i] * fresh * rng.normal(1, 0.06)
                dist = dpm * dur
                hsr = dist * hsr0 * max(rng.normal(1, 0.18), 0.2)
                sprint = hsr * rng.uniform(0.22, 0.40)
                hr_frac = np.clip(hr0 * hr_tend[i] / fitness[i] * rng.normal(1, 0.15), 0, 0.85)
                b5 = np.clip(b50 * rng.normal(1, 0.15), 0, 0.9)
                hr4, hr5 = dur * hr_frac * (1 - b5), dur * hr_frac * b5
                rows.append(dict(
                    player=p, date=date, session_type=stype,
                    total_distance=dist, total_duration=dur,
                    player_load=dist / 9.5 * rng.normal(1, 0.06),
                    hir_distance=hsr - sprint, sprint_distance=sprint, total_18_plus=hsr,
                    max_velocity=min(top_speed[i] * vmax0 * rng.normal(1, 0.03), top_speed[i]),
                    accels=rng.poisson(acc0 * dur), decels=rng.poisson(acc0 * 1.1 * dur),
                    hr4_duration=hr4, hr5_duration=hr5,
                    hr4_distance=min(hr4 * dpm * 1.25, dist * 0.7),
                    hr5_distance=min(hr5 * dpm * 1.45, dist * 0.3),
                    dist_per_min=dpm))
    df = pd.DataFrame(rows)
    df["highest_all_session"] = df.groupby("player")["max_velocity"].transform("max")

    # Referensi Match Day = rata-rata pertandingan penuh (≥70 menit) tiap pemain
    md = df[(df["session_type"] == "MD") & (df["total_duration"] >= 70)]
    ref = md.groupby("player")[["total_distance", "player_load", "dist_per_min"]].mean()
    ref = ref.reindex(players).fillna(ref.mean()).add_suffix("_md")
    df = df.join(ref, on="player")
    df["dist_per_min_of_md"] = 100 * df["dist_per_min"] / df["dist_per_min_md"]
    df["pct_distance_of_md"] = 100 * df["total_distance"] / df["total_distance_md"]
    df["pct_load_of_md"] = 100 * df["player_load"] / df["player_load_md"]
    df = df.drop(columns=ref.columns)

    # Tambahkan "kotoran" khas data lapangan: sel kosong, glitch GPS, duplikat
    feat = list(_DEFAULT_COLUMN_MAP)
    for c in feat:
        df.loc[rng.random(len(df)) < 0.015, c] = np.nan
    df.loc[rng.choice(len(df), 3, replace=False), "total_distance"] = -1
    df.loc[rng.choice(len(df), 2, replace=False), "max_velocity"] = 99.9
    df = pd.concat([df, df.sample(5, random_state=seed)], ignore_index=True)

    # Format seperti file export: durasi "hh:mm:ss", tanggal dd/mm/yyyy, header asli
    for c in DURATION_FEATURES:
        df[c] = df[c].map(_fmt_hms)
    df["date"] = df["date"].dt.strftime("%d/%m/%Y")
    num = [c for c in feat if c not in DURATION_FEATURES]
    df[num] = df[num].round(1)
    inverse = {**{k: v for k, v in _DEFAULT_ID_COLUMNS.items() if v}, **_DEFAULT_COLUMN_MAP}
    return df.rename(columns=inverse)


# =============================================================================
# BAGIAN 8 — MAIN
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="FatigueSense — prediksi stamina pemain (0–100%)")
    p.add_argument("--data", help="Path CSV/XLSX data tracker. Kosongkan untuk mode demo.")
    p.add_argument("--model", default="auto", choices=["auto", "rf", "xgb"],
                   help="auto = bandingkan RF & XGBoost lalu pilih MAE terkecil")
    p.add_argument("--scaler", default="standard", choices=["standard", "minmax", "none"])
    p.add_argument("--predict-date", help="Tanggal sesi yang diprediksi (YYYY-MM-DD). "
                                          "Default: tanggal terakhir di data.")
    p.add_argument("--outdir", default="output")
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    demo = args.data is None

    print("\n[1] LOAD DATA")
    if demo:
        data_path = outdir / "demo_dataset.csv"
        make_demo_dataset().to_csv(data_path, index=False)
        print(f"  Mode DEMO: data dummy disimpan di {data_path} (contoh format export)")
    else:
        data_path = Path(args.data)
    raw = load_raw_data(data_path)
    print(f"  {len(raw)} baris × {raw.shape[1]} kolom dari {data_path.name}")

    print("\n[2] PREPROCESSING")
    df = engineer_features(clean_data(raw))
    feature_cols = get_feature_columns(df)
    print(f"  {len(feature_cols)} fitur dipakai: {feature_cols}")

    print("\n[3] LABEL STAMINA")
    df["stamina_target"], label_src = build_target(df)
    df = df[df["stamina_target"].notna()].reset_index(drop=True)
    print(f"  Sumber label: {label_src}")
    print(f"  Distribusi: rata-rata {df['stamina_target'].mean():.1f}% | "
          f"min {df['stamina_target'].min():.1f}% | max {df['stamina_target'].max():.1f}%")

    # Tanggal yang akan diprediksi. Model dilatih HANYA dengan sesi sebelum tanggal
    # ini, sehingga prediksinya benar-benar untuk data "baru" (simulasi pemakaian nyata).
    has_date = "date" in df.columns and df["date"].notna().any()
    target_date = None
    if has_date:
        if args.predict_date:
            target_date = pd.Timestamp(args.predict_date)
        elif demo and "session_type" in df.columns:
            target_date = df.loc[df["session_type"] == "MD", "date"].max()  # match terakhir
        else:
            target_date = df["date"].max()
        train_df = df[df["date"] < target_date]
        if len(train_df) < 100:
            warnings.warn("Data sebelum tanggal prediksi < 100 baris; memakai semua data untuk latih.")
            train_df = df
    else:
        train_df = df

    print("\n[4] TRAINING & EVALUASI")
    pipe, report = train_and_evaluate(train_df, feature_cols, args.model, args.scaler)
    bundle = {"pipeline": pipe, "feature_cols": feature_cols, "model_name": report["model"],
              "label_source": label_src, "column_map": COLUMN_MAP, "id_columns": ID_COLUMNS,
              "status_thresholds": STATUS_THRESHOLDS}
    model_path = outdir / "fatiguesense_model.joblib"
    joblib.dump(bundle, model_path)
    print(f"\n  Model disimpan: {model_path}")

    print("\n[5] PREDIKSI STAMINA")
    pred = predict_stamina(bundle, raw)   # raw berisi riwayat → ACWR bisa dihitung
    if target_date is not None:
        board = pred[pred["date"] == target_date].copy()
        tag = f"{target_date:%Y-%m-%d}"
        stype = (board["session_type"].mode().iat[0]
                 if "session_type" in board.columns and len(board) else "")
        subtitle = (f"Sesi {format_tanggal(target_date)}" + (f" ({stype})" if stype else "")
                    + f"  ·  Siap ≥{STATUS_THRESHOLDS['SIAP']}%  ·  Pantau "
                      f"{STATUS_THRESHOLDS['PANTAU']}–{STATUS_THRESHOLDS['SIAP'] - 1}%  ·  "
                      f"Rotasi <{STATUS_THRESHOLDS['PANTAU']}%")
    else:
        board, tag, subtitle = pred.tail(25).copy(), "terbaru", "25 baris terakhir"
    if board.empty:
        raise SystemExit(f"Tidak ada sesi pada tanggal {target_date:%Y-%m-%d}.")

    keep = [c for c in ("player", "date", "session_type", "total_duration",
                        "stamina_pred", "status") if c in board.columns]
    csv_path = outdir / f"prediksi_stamina_{tag}.csv"
    board.sort_values("stamina_pred")[keep].to_csv(csv_path, index=False)
    print_stamina_board(board)

    # Mode demo: bandingkan dengan label sintetis hari itu (sanity check)
    if demo:
        truth = df.loc[df["date"] == target_date, ["player", "stamina_target"]]
        chk = board.merge(truth, on="player")
        print(f"\n  Cek hari prediksi vs label sintetis: MAE "
              f"{mean_absolute_error(chk['stamina_target'], chk['stamina_pred']):.2f} poin%")

    png_path = outdir / f"stamina_board_{tag}.png"
    plot_stamina_board(board, png_path, "FatigueSense — Sisa Stamina Pemain", subtitle)
    print(f"\n  Tabel  : {csv_path}\n  Gambar : {png_path}")
    rotasi = board.loc[board["status"] == "ROTASI"].sort_values("stamina_pred")
    names = rotasi["player"] if "player" in rotasi.columns else rotasi.index
    print(f"  Prioritas rotasi: {', '.join(map(str, names)) or '-'}")


if __name__ == "__main__":
    main()
