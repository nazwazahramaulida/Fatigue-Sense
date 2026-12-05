# -*- coding: utf-8 -*-
"""
==============================================================================
 FatigueSense — Aplikasi Web (Streamlit)
==============================================================================
Antarmuka untuk pipeline di fatiguesense.py:
  1. Data & Kolom   : upload export tracker (CSV/Excel) atau pakai data demo,
                      cocokkan nama kolom, lihat hasil pembersihan data
  2. Training       : latih & evaluasi model (Random Forest / XGBoost)
  3. Stamina Board  : sisa stamina tiap pemain ala game + riwayat per pemain
  4. Model Tersimpan: pakai file model .joblib untuk data sesi baru
  5. Panduan

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

Catatan: semua logika ML ada di fatiguesense.py. File ini hanya UI.
Konfigurasi (bobot label, pemetaan kolom, dst.) diteruskan ke modul tersebut
lewat apply_config(). Cocok untuk prototipe 1 pengguna; untuk banyak pengguna
sekaligus, ubah fatiguesense.py agar konfigurasi dikirim sebagai parameter.
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import io
import json
import warnings

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import streamlit as st

import fatiguesense as fs

st.set_page_config(page_title="FatigueSense", page_icon="🔋", layout="wide")

# =============================================================================
# Konstanta tampilan
# =============================================================================
BG = "#141413"          # samakan dengan .streamlit/config.toml
CARD = "#1f1f1d"
INK, INK2, MUTED = "#f0efec", "#c3c2b7", "#898781"
GRID, TRACK = "#2c2c2a", "#2c2c2a"
BLUE = "#3987e5"        # warna seri tunggal (grafik)
NONE_OPT = "— tidak ada —"

FEATURE_GROUPS = {
    "1 · Beban Volume": ["total_distance", "total_duration", "player_load"],
    "2 · Kecepatan Tinggi & Sprint": ["hir_distance", "sprint_distance", "total_18_plus",
                                      "max_velocity", "highest_all_session"],
    "3 · Stres Mekanis": ["accels", "decels"],
    "4 · Beban Kardiovaskular": ["hr4_distance", "hr4_duration", "hr5_distance", "hr5_duration"],
    "5 · Kepadatan & Rasio": ["dist_per_min", "dist_per_min_of_md", "pct_distance_of_md",
                              "pct_load_of_md"],
}
ID_LABELS = {"player": "Nama pemain", "date": "Tanggal sesi", "session_type": "Jenis sesi (MD, MD-1, …)"}

# Nama ramah untuk ditampilkan (fitur turunan dijelaskan singkat)
FEATURE_LABELS = {**fs._DEFAULT_COLUMN_MAP, **{
    "load_per_min": "Player Load / menit",
    "hsr_per_min": "Jarak >18 km/j / menit",
    "sprint_per_min": "Jarak sprint / menit",
    "hsr_ratio": "Rasio jarak >18 km/j",
    "pct_max_velocity": "% kecepatan maks pribadi",
    "acc_dec_total": "Total accel + decel",
    "acc_dec_per_min": "Accel + decel / menit",
    "hr_high_duration": "Menit di HR band 4+5",
    "hr_high_pct": "% waktu di HR band 4+5",
    "hr5_share": "Porsi HR band 5",
    "acute_load_7d": "Beban akut 7 hari",
    "chronic_load_28d": "Beban kronis 28 hari",
    "acwr": "ACWR (akut : kronis)",
}}

STATUS_TEXT = {"SIAP": "Siap", "PANTAU": "Pantau", "ROTASI": "Rotasi"}

st.markdown(f"""<style>
.fs-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px;margin:4px 0 8px}}
.fs-card{{background:{CARD};border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:12px 14px}}
.fs-top{{display:flex;justify-content:space-between;align-items:baseline;gap:8px}}
.fs-name{{color:{INK};font-weight:600;font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.fs-min{{color:{MUTED};font-size:12px;white-space:nowrap}}
.fs-row{{display:flex;justify-content:space-between;align-items:center;margin:6px 0 8px}}
.fs-pct{{color:{INK};font-size:28px;font-weight:700;line-height:1}}
.fs-pill{{color:{INK2};font-size:13px;white-space:nowrap}}
.fs-pill b{{font-weight:700;margin-right:4px}}
.fs-bar{{position:relative;height:9px;background:{TRACK};border-radius:5px;overflow:hidden}}
.fs-fill{{position:absolute;left:0;top:0;bottom:0;border-radius:5px}}
.fs-notch{{position:absolute;top:0;bottom:0;width:2px;background:{CARD}}}
.fs-sub{{color:{MUTED};font-size:12px;margin-top:8px}}
</style>""", unsafe_allow_html=True)


# =============================================================================
# Utilitas
# =============================================================================
@contextlib.contextmanager
def capture_output():
    """Tangkap print() dari fatiguesense.py agar bisa ditampilkan sebagai log."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield buf


@st.cache_data(show_spinner=False)
def load_demo() -> pd.DataFrame:
    return fs.make_demo_dataset()


@st.cache_data(show_spinner=False)
def load_uploaded(name: str, data: bytes) -> pd.DataFrame:
    buf = io.BytesIO(data)
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buf, sheet_name=0)
    return pd.read_csv(buf, sep=None, engine="python", encoding="utf-8-sig")


def auto_match(columns, header: str | None) -> str | None:
    """Cari kolom di file yang cocok dengan nama header default (longgar)."""
    if not header:
        return None
    lookup = {fs._norm_name(c): c for c in columns}
    return lookup.get(fs._norm_name(header))


def apply_config(cfg: dict) -> None:
    """Teruskan pengaturan dari UI ke modul fatiguesense."""
    fs.COLUMN_MAP = dict(cfg["column_map"])
    fs.ID_COLUMNS = dict(cfg["id_columns"])
    fs.REAL_LABEL_COLUMN = cfg["real_label_column"]
    fs.REAL_LABEL_TYPE = cfg["real_label_type"]
    fs.LABEL_WEIGHTS = dict(cfg["label_weights"])
    fs.INDIVIDUAL_WEIGHT = cfg["individual_weight"]
    fs.ACWR_PENALTY = cfg["acwr_penalty"]
    fs.DATE_DAYFIRST = cfg["dayfirst"]
    fs.DECIMAL_COMMA = cfg["decimal_comma"]
    fs.NUMERIC_DURATION_UNIT = cfg["duration_unit"]
    fs.STATUS_THRESHOLDS = dict(cfg["thresholds"])
    fast = cfg["speed"] == "cepat"
    fs.RF_N_ESTIMATORS = 150 if fast else 400
    fs.CV_FOLDS = 3 if fast else 5
    fs.PERM_REPEATS = 3 if fast else 5


def cfg_key(cfg: dict, exclude=("thresholds",)) -> str:
    """Sidik jari pengaturan (ambang status tidak perlu training ulang)."""
    return json.dumps({k: v for k, v in cfg.items() if k not in exclude}, sort_keys=True, default=str)


@st.cache_data(show_spinner=False)
def prepare(_raw: pd.DataFrame, data_id: str, key: str, cfg: dict):
    """Bersihkan data, buat fitur & label. Di-cache per (data, pengaturan)."""
    apply_config(cfg)
    with capture_output() as log:
        df = fs.engineer_features(fs.clean_data(_raw))
        feature_cols = fs.get_feature_columns(df)
        if not feature_cols:
            return df, [], None, log.getvalue()
        df["stamina_target"], label_src = fs.build_target(df)
    return df, feature_cols, label_src, log.getvalue()


def with_status(df: pd.DataFrame) -> pd.DataFrame:
    """Hitung ulang status dengan ambang terbaru (tanpa training ulang)."""
    out = df.copy()
    out["status"] = out["stamina_pred"].map(fs.stamina_status)
    return out


def show_fig(fig) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)  # hindari kebocoran memori figur matplotlib


@st.cache_data(show_spinner=False)
def board_png(board: pd.DataFrame, note: str, th_key: str) -> bytes:
    png = io.BytesIO()
    fs.plot_stamina_board(board, png, "FatigueSense — Sisa Stamina Pemain", note)
    return png.getvalue()


def date_options(dates) -> list[str]:
    """Tanggal unik (terbaru dulu) sebagai string 'YYYY-MM-DD' agar aman untuk widget."""
    return sorted({pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates if pd.notna(d)}, reverse=True)


def dark_axes(fig, ax):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)


# =============================================================================
# Komponen tampilan
# =============================================================================
def card_html(r: pd.Series, thresholds: dict) -> str:
    """Satu kartu pemain: nama, menit, angka stamina, status (ikon + teks), bar."""
    st_style = fs.STATUS_STYLE[r["status"]]
    pct = float(r["stamina_pred"])
    name = html.escape(str(r.get("player", "-")))
    mins = f"{r['total_duration']:.0f} mnt" if pd.notna(r.get("total_duration")) else ""
    sub = []
    if pd.notna(r.get("session_type")) and str(r.get("session_type")) not in ("", "nan"):
        sub.append(html.escape(str(r["session_type"])))
    if pd.notna(r.get("date")):
        sub.append(fs.format_tanggal(r["date"]))
    notches = "".join(f'<div class="fs-notch" style="left:calc({v}% - 1px)"></div>'
                      for v in thresholds.values())
    return (f'<div class="fs-card"><div class="fs-top"><span class="fs-name">{name}</span>'
            f'<span class="fs-min">{mins}</span></div>'
            f'<div class="fs-row"><span class="fs-pct">{pct:.0f}%</span>'
            f'<span class="fs-pill"><b style="color:{st_style["color"]}">{st_style["icon"]}</b>'
            f'{STATUS_TEXT[r["status"]]}</span></div>'
            f'<div class="fs-bar"><div class="fs-fill" style="width:{pct:.1f}%;'
            f'background:{st_style["color"]}"></div>{notches}</div>'
            f'<div class="fs-sub">{" · ".join(sub)}</div></div>')


def render_board(board: pd.DataFrame, key_prefix: str, title_note: str = "") -> None:
    """Ringkasan status + grid kartu + tombol unduh."""
    th = fs.STATUS_THRESHOLDS
    board = with_status(board).sort_values("stamina_pred")
    counts = board["status"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("✖ Rotasi", int(counts.get("ROTASI", 0)), help=f"Stamina < {th['PANTAU']}%", border=True)
    c2.metric("! Pantau", int(counts.get("PANTAU", 0)),
              help=f"Stamina {th['PANTAU']}–{th['SIAP'] - 1}%", border=True)
    c3.metric("✔ Siap", int(counts.get("SIAP", 0)), help=f"Stamina ≥ {th['SIAP']}%", border=True)
    c4.metric("Rata-rata stamina", f"{board['stamina_pred'].mean():.0f}%", border=True)
    if title_note:
        st.caption(title_note)

    cards = "".join(card_html(r, th) for _, r in board.iterrows())
    st.markdown(f'<div class="fs-grid">{cards}</div>', unsafe_allow_html=True)

    keep = [c for c in ("player", "date", "session_type", "total_duration",
                        "stamina_pred", "status") if c in board.columns]
    table = board[keep].rename(columns={"player": "Pemain", "date": "Tanggal",
                                        "session_type": "Sesi", "total_duration": "Menit",
                                        "stamina_pred": "Stamina (%)", "status": "Status"})
    with st.expander("Lihat sebagai tabel"):
        st.dataframe(table, hide_index=True, width="stretch")

    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇ Unduh CSV", table.to_csv(index=False).encode("utf-8"),
                       file_name=f"prediksi_stamina_{key_prefix}.csv", mime="text/csv",
                       key=f"csv_{key_prefix}", width="stretch")
    d2.download_button("⬇ Unduh gambar PNG",
                       board_png(board, title_note or "", json.dumps(th, sort_keys=True)),
                       file_name=f"stamina_board_{key_prefix}.png", mime="image/png",
                       key=f"png_{key_prefix}", width="stretch")


def importance_chart(importance: pd.Series, top: int = 12):
    imp = importance.head(top)[::-1]
    labels = [FEATURE_LABELS.get(f, f) for f in imp.index]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 0.6), dpi=150)
    dark_axes(fig, ax)
    ax.barh(labels, imp.clip(lower=0), height=0.6, color=BLUE)
    for i, v in enumerate(imp):
        ax.text(max(v, 0) + imp.max() * 0.01, i, f"{v:.2f}", va="center", color=INK2, fontsize=8.5)
    ax.tick_params(axis="y", colors=INK, labelsize=9)
    ax.set_xticks([])
    ax.set_xlim(0, max(imp.max(), 1e-9) * 1.15)
    fig.tight_layout()
    return fig


def history_chart(hist: pd.DataFrame, cutoff) -> plt.Figure:
    th = fs.STATUS_THRESHOLDS
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    dark_axes(fig, ax)
    for v in th.values():
        ax.axhline(v, color=GRID, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(1.005, th["SIAP"], f" Siap ≥{th['SIAP']}", transform=ax.get_yaxis_transform(),
            color=MUTED, fontsize=8, va="center")
    ax.text(1.005, th["PANTAU"], f" Rotasi <{th['PANTAU']}", transform=ax.get_yaxis_transform(),
            color=MUTED, fontsize=8, va="center")
    if cutoff is not None:
        ax.axvline(cutoff, color=MUTED, lw=1, zorder=1)
        ax.text(cutoff, 102, "← data latih  ", color=MUTED, fontsize=8, va="bottom", ha="right")
    ax.plot(hist["date"], hist["stamina_pred"], color=BLUE, lw=2, zorder=2)
    ax.scatter(hist["date"], hist["stamina_pred"], s=36, zorder=3, edgecolors=BG, linewidths=1.5,
               c=[fs.STATUS_STYLE[s]["color"] for s in hist["status"]])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: " ".join(fs.format_tanggal(mdates.num2date(x)).split()[:2])))
    fig.tight_layout()
    return fig


# =============================================================================
# SIDEBAR — sumber data & pengaturan
# =============================================================================
with st.sidebar:
    st.title("🔋 FatigueSense")
    st.caption("Prediksi sisa stamina pemain sepak bola dari data GPS tracker")

    source = st.radio("Sumber data", ["Data demo", "Upload file"], horizontal=True)
    raw, data_id, data_name = None, None, None
    if source == "Upload file":
        up = st.file_uploader("File export tracker (CSV / Excel)", type=["csv", "xlsx", "xls"],
                              help="1 baris = 1 pemain × 1 sesi (baris total sesi, bukan per drill).")
        if up is not None:
            content = up.getvalue()
            try:
                raw = load_uploaded(up.name, content)
                data_id, data_name = hashlib.md5(content).hexdigest()[:10], up.name
            except Exception as e:  # noqa: BLE001
                st.error(f"Gagal membaca file: {e}")
    else:
        raw, data_id, data_name = load_demo(), "demo", "Data demo (22 pemain, 10 minggu)"

    st.divider()
    st.subheader("Model")
    model_choice = st.selectbox(
        "Algoritma", ["auto", "rf", "xgb"],
        format_func={"auto": "Otomatis (bandingkan RF & XGBoost)", "rf": "Random Forest",
                     "xgb": "XGBoost"}.get)
    scaler = st.selectbox(
        "Normalisasi fitur", ["standard", "minmax", "none"],
        format_func={"standard": "StandardScaler (z-score)", "minmax": "MinMaxScaler (0–1)",
                     "none": "Tanpa normalisasi"}.get)
    speed = st.radio("Mode training", ["cepat", "akurat"], horizontal=True,
                     format_func=str.capitalize,
                     help="Cepat: 150 pohon, 3-fold CV. Akurat: 400 pohon, 5-fold CV.")

    with st.expander("Bobot label sintetis"):
        st.caption("Dipakai hanya jika belum ada kolom label asli.")
        w_load = st.slider("Player Load", 0.0, 1.0, 0.30, 0.05)
        w_hr = st.slider("Heart Rate (band 4 & 5)", 0.0, 1.0, 0.30, 0.05)
        w_dist = st.slider("Distance (total + >18 km/j)", 0.0, 1.0, 0.25, 0.05)
        w_mech = st.slider("Accel / Decel", 0.0, 1.0, 0.15, 0.05)
        indiv = st.slider("Bandingkan ke riwayat pemain sendiri", 0.0, 1.0, 0.5, 0.1,
                          help="0 = beban dibandingkan ke seluruh tim; 1 = ke kebiasaan pemain itu.")
        acwr_pen = st.slider("Penalti lonjakan beban (ACWR)", 0.0, 0.5, 0.15, 0.05)

    with st.expander("Ambang status"):
        pantau, siap = st.slider("Batas Rotasi | Siap (%)", 5, 95, (40, 70), 5,
                                 help="Di bawah batas kiri = Rotasi; di atas batas kanan = Siap.")

    with st.expander("Format data"):
        dayfirst = st.toggle("Tanggal hari-dulu (25/10/2026)", value=True)
        decimal_comma = st.toggle("Koma sebagai desimal (1.234,5)", value=False)
        duration_unit = st.selectbox(
            "Satuan durasi jika berupa angka", ["minutes", "seconds", "excel_days"],
            format_func={"minutes": "Menit", "seconds": "Detik",
                         "excel_days": "Pecahan hari (Excel)"}.get,
            help="Durasi format teks 'hh:mm:ss' selalu terbaca otomatis.")


# =============================================================================
# HEADER
# =============================================================================
st.title("FatigueSense")
st.caption("Data GPS tracker → model regresi → sisa stamina 0–100% per pemain, "
           "supaya pelatih fisik cepat melihat siapa yang perlu rotasi.")

if raw is None:
    st.info("⬅ Pilih **Data demo** atau upload file export tracker di sidebar untuk mulai.")
    st.stop()

tab_data, tab_train, tab_board, tab_saved, tab_help = st.tabs(
    ["📋 Data & Kolom", "🧠 Training", "🔋 Stamina Board", "🔮 Model Tersimpan", "ℹ️ Panduan"])

# =============================================================================
# TAB 1 — DATA & PEMETAAN KOLOM
# =============================================================================
with tab_data:
    st.subheader(data_name)
    m1, m2 = st.columns(2)
    m1.metric("Baris", f"{len(raw):,}".replace(",", "."), border=True)
    m2.metric("Kolom", raw.shape[1], border=True)
    with st.expander("Pratinjau data mentah", expanded=False):
        st.dataframe(raw.head(100), width="stretch")

    st.markdown("#### Pemetaan kolom")
    st.caption("Kolom dicocokkan otomatis. Kalau nama header di file-mu berbeda, pilih manual. "
               "Fitur yang tidak ada boleh dibiarkan '— tidak ada —'.")
    options = [NONE_OPT] + [str(c) for c in raw.columns]

    def pick(label: str, internal: str, default_header: str | None, col) -> str | None:
        match = auto_match(raw.columns, default_header)
        idx = options.index(str(match)) if match is not None else 0
        val = col.selectbox(label, options, index=idx, key=f"map_{internal}_{data_id}")
        return None if val == NONE_OPT else val

    id_cols = {}
    cols = st.columns(3)
    for (internal, label), col in zip(ID_LABELS.items(), cols):
        id_cols[internal] = pick(label, internal, fs._DEFAULT_ID_COLUMNS.get(internal), col)

    column_map = {}
    for group, feats in FEATURE_GROUPS.items():
        st.markdown(f"**{group}**")
        cols = st.columns(3)
        for i, internal in enumerate(feats):
            column_map[internal] = pick(fs._DEFAULT_COLUMN_MAP[internal], internal,
                                        fs._DEFAULT_COLUMN_MAP[internal], cols[i % 3])

    used = [v for v in list(id_cols.values()) + list(column_map.values()) if v]
    dupes = sorted({v for v in used if used.count(v) > 1})
    if dupes:
        st.warning(f"Kolom dipakai lebih dari sekali: {dupes}. Periksa pemetaan.")

    st.markdown("#### Label (target)")
    lc1, lc2 = st.columns(2)
    label_col = lc1.selectbox(
        "Kolom label asli (opsional)", [NONE_OPT] + [o for o in options[1:] if o not in used],
        key=f"label_{data_id}",
        help="Mis. RPE (Borg CR-10) yang diisi pemain ±30 menit setelah sesi. "
             "Kosongkan untuk memakai label sintetis.")
    label_type = lc2.radio("Tipe label", ["rpe_cr10", "percent"], horizontal=True,
                           format_func={"rpe_cr10": "RPE 0–10", "percent": "Stamina 0–100%"}.get,
                           disabled=label_col == NONE_OPT, key=f"labeltype_{data_id}")

# Kumpulkan semua pengaturan → teruskan ke fatiguesense.py
cfg = {
    "column_map": column_map,
    "id_columns": id_cols,
    "real_label_column": None if label_col == NONE_OPT else label_col,
    "real_label_type": label_type,
    "label_weights": {"player_load": w_load, "heart_rate": w_hr,
                      "distance": w_dist, "mechanical": w_mech},
    "individual_weight": indiv,
    "acwr_penalty": acwr_pen,
    "dayfirst": dayfirst,
    "decimal_comma": decimal_comma,
    "duration_unit": duration_unit,
    "thresholds": {"SIAP": siap, "PANTAU": pantau},
    "model": model_choice,
    "scaler": scaler,
    "speed": speed,
}
apply_config(cfg)
key_now = cfg_key(cfg)

prep_error = None
try:
    df, feature_cols, label_src, prep_log = prepare(raw, data_id, key_now, cfg)
except Exception as e:  # noqa: BLE001
    df, feature_cols, label_src, prep_log, prep_error = None, [], None, "", str(e)

with tab_data:
    st.markdown("#### Hasil pembersihan")
    if prep_error:
        st.error(f"Data belum bisa diproses: {prep_error}")
    elif not feature_cols:
        st.error("Tidak ada fitur yang terbaca. Periksa pemetaan kolom di atas.")
    else:
        n_found = sum(1 for v in column_map.values() if v)
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Fitur tracker terpetakan", f"{n_found}/{len(column_map)}", border=True)
        h2.metric("Fitur dipakai model", len(feature_cols), border=True,
                  help="Fitur asli + fitur turunan (per menit, rasio, ACWR).")
        h3.metric("Baris bersih", f"{len(df):,}".replace(",", "."), border=True)
        h4.metric("Pemain", df["player"].nunique() if "player" in df else "–", border=True)
        if "date" in df and df["date"].notna().any():
            st.caption(f"Rentang tanggal: {fs.format_tanggal(df['date'].min())} – "
                       f"{fs.format_tanggal(df['date'].max())} · "
                       f"{df['date'].nunique()} hari sesi")
        with st.expander("Log pembersihan & label"):
            st.code(prep_log.strip() or "(tidak ada pesan)", language=None)

# =============================================================================
# TAB 2 — TRAINING
# =============================================================================
has_date = df is not None and "date" in df.columns and df["date"].notna().any()

with tab_train:
    if prep_error or not feature_cols:
        st.warning("Selesaikan pemetaan kolom di tab **Data & Kolom** dulu.")
    else:
        st.markdown(f"**Label:** {label_src}")
        cutoff = None
        if has_date:
            dates = date_options(df["date"])
            default = 0
            if data_id == "demo" and "session_type" in df.columns:  # demo: match terakhir
                last_md = df.loc[df["session_type"] == "MD", "date"].max().strftime("%Y-%m-%d")
                default = dates.index(last_md) if last_md in dates else 0
            cutoff = pd.Timestamp(st.selectbox(
                "Sesi yang ingin diprediksi", dates, index=default, format_func=fs.format_tanggal,
                key=f"cutoff_{data_id}",
                help="Model dilatih HANYA dengan sesi sebelum tanggal ini, sehingga prediksi "
                     "untuk tanggal ini benar-benar 'data baru' (seperti pemakaian nyata)."))
            train_df = df[(df["date"] < cutoff) & df["stamina_target"].notna()]
            st.caption(f"Data latih: {len(train_df)} baris sebelum {fs.format_tanggal(cutoff)}.")
        else:
            train_df = df[df["stamina_target"].notna()]
            st.caption("Tidak ada kolom tanggal: model dilatih dengan semua data (split acak).")

        enough = len(train_df) >= 40 and (not has_date or train_df["date"].nunique() >= 4)
        if not enough:
            st.error("Data latih terlalu sedikit (minimal ±40 baris dari ≥4 hari sesi). "
                     "Pilih tanggal prediksi yang lebih akhir atau tambah data.")

        if st.button("🚀 Latih model", type="primary", disabled=not enough):
            apply_config(cfg)
            with st.status("Melatih model…", expanded=True) as status:
                st.write(f"Data latih: {len(train_df)} baris · {len(feature_cols)} fitur")
                st.write("Cross-validation & evaluasi di data uji…")
                with capture_output() as log:
                    pipe, report = fs.train_and_evaluate(train_df, feature_cols,
                                                         model_choice, scaler)
                st.write("Memprediksi stamina semua sesi…")
                bundle = {"pipeline": pipe, "feature_cols": feature_cols,
                          "model_name": report["model"], "label_source": label_src,
                          "column_map": dict(fs.COLUMN_MAP), "id_columns": dict(fs.ID_COLUMNS),
                          "status_thresholds": dict(fs.STATUS_THRESHOLDS)}
                with capture_output():
                    pred_all = fs.predict_stamina(bundle, raw)
                model_buf = io.BytesIO()
                joblib.dump(bundle, model_buf, compress=3)
                st.session_state["result"] = {
                    "bundle": bundle, "model_bytes": model_buf.getvalue(), "report": report, "pred_all": pred_all,
                    "cutoff": cutoff, "label_src": label_src, "log": log.getvalue(),
                    "key": key_now, "data_id": data_id,
                    "synthetic": label_src.startswith("SINTETIS"),
                }
                status.update(label=f"Selesai — model terpilih: {report['model']}",
                              state="complete", expanded=False)

    res = st.session_state.get("result")
    if res and res["data_id"] == data_id:
        if res["key"] != key_now:
            st.info("Pengaturan berubah sejak training terakhir. Klik **Latih model** lagi "
                    "untuk memperbarui hasil.")
        rep, t = res["report"], res["report"]["test"]
        st.markdown(f"### Hasil — {rep['model']}")
        if res["synthetic"]:
            st.warning(
                "**Label masih sintetis.** Label dihitung dari fitur yang sama dengan input model, "
                "jadi skor setinggi ini hanya membuktikan pipeline berjalan, bukan bahwa model "
                "memprediksi kelelahan sungguhan. Untuk validasi, gunakan label terpisah "
                "seperti RPE pasca-sesi, kuesioner wellness, atau CMJ.", icon="⚠️")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("MAE data uji", f"{t['MAE']:.1f} poin%", border=True,
                  help="Rata-rata selisih prediksi vs label (poin persen). Makin kecil makin baik.")
        k2.metric("R²", f"{t['R2']:.3f}", border=True,
                  help="Porsi variasi label yang dijelaskan model (1 = sempurna).")
        k3.metric("MAE tebakan naif", f"{t['MAE_baseline']:.1f} poin%", border=True,
                  help="Jika selalu menebak rata-rata data latih. Model harus jauh di bawah ini.")
        k4.metric("Status cocok", f"{t['status_agreement']:.0%}", border=True,
                  help="Seberapa sering kategori Siap/Pantau/Rotasi prediksi = label.")
        st.caption(f"Split evaluasi: {rep['split']}")

        g1, g2 = st.columns([3, 2])
        with g1:
            st.markdown("**Fitur paling berpengaruh**")
            st.caption("Kenaikan MAE (poin%) jika nilai fitur diacak — makin besar makin penting.")
            show_fig(importance_chart(rep["importance"]))
        with g2:
            st.markdown("**Perbandingan model (cross-validation)**")
            cv = rep["cv"].drop(columns="key").round(3)
            st.dataframe(cv, hide_index=True, width="stretch")
            st.download_button("⬇ Unduh model (.joblib)", res["model_bytes"],
                               file_name="fatiguesense_model.joblib",
                               mime="application/octet-stream", width="stretch",
                               help="Bisa dimuat lagi di tab Model Tersimpan atau lewat "
                                    "fatiguesense.load_and_predict().")
        with st.expander("Log training"):
            st.code(res["log"].strip(), language=None)

# =============================================================================
# TAB 3 — STAMINA BOARD
# =============================================================================
with tab_board:
    res = st.session_state.get("result")
    if not res or res["data_id"] != data_id:
        st.info("Latih model dulu di tab **🧠 Training**.")
    else:
        pred = with_status(res["pred_all"])
        cutoff = res["cutoff"]
        if "date" in pred.columns and pred["date"].notna().any():
            dates = date_options(pred["date"])
            cut_s = cutoff.strftime("%Y-%m-%d") if cutoff is not None else None
            idx = dates.index(cut_s) if cut_s in dates else 0
            b1, b2 = st.columns([2, 3])
            sel = pd.Timestamp(b1.selectbox("Tanggal sesi", dates, index=idx,
                                            format_func=fs.format_tanggal, key="board_date"))
            board = pred[pred["date"] == sel]
            stype = ""
            if "session_type" in board.columns and board["session_type"].notna().any():
                stype = f" ({board['session_type'].mode().iat[0]})"
            in_sample = cutoff is not None and sel < cutoff
            note = (f"Sesi {fs.format_tanggal(sel)}{stype} · "
                    + ("termasuk data latih (prediksi in-sample)" if in_sample
                       else "prediksi data baru (out-of-sample)"))
            tag = f"{sel:%Y-%m-%d}"
        else:
            board, note, tag = pred.tail(30), "30 baris terakhir (data tanpa tanggal)", "terbaru"

        render_board(board, tag, note)

        if "player" in pred.columns and "date" in pred.columns and pred["date"].notna().any():
            st.divider()
            st.markdown("#### Riwayat stamina pemain")
            players = sorted(pred["player"].dropna().unique())
            lowest = board.sort_values("stamina_pred")["player"].iat[0] if len(board) else players[0]
            p = st.selectbox("Pemain", players, index=players.index(lowest), key="hist_player")
            hist = pred[pred["player"] == p].sort_values("date")
            show_fig(history_chart(hist, cutoff))
            st.caption("Titik = 1 sesi, warna = status. Sesi sebelum garis vertikal dipakai "
                       "untuk melatih model.")

# =============================================================================
# TAB 4 — MODEL TERSIMPAN
# =============================================================================
with tab_saved:
    st.markdown("Pakai model yang sudah diunduh untuk data sesi baru, tanpa training ulang. "
                "Sertakan juga riwayat ±4 minggu terakhir agar fitur ACWR bisa dihitung.")
    st.caption("⚠️ File .joblib bisa menjalankan kode saat dimuat. Hanya muat model buatanmu sendiri.")
    s1, s2 = st.columns(2)
    model_file = s1.file_uploader("File model (.joblib)", type=["joblib"], key="saved_model")
    new_file = s2.file_uploader("Data sesi baru (CSV / Excel)", type=["csv", "xlsx", "xls"],
                                key="saved_data")
    if model_file and new_file:
        try:
            saved = joblib.load(io.BytesIO(model_file.getvalue()))
            new_raw = load_uploaded(new_file.name, new_file.getvalue())
            # gunakan pemetaan kolom yang tersimpan bersama model
            fs.COLUMN_MAP = dict(saved["column_map"])
            fs.ID_COLUMNS = dict(saved["id_columns"])
            with capture_output():
                new_pred = fs.predict_stamina(saved, new_raw)
            apply_config(cfg)  # kembalikan pengaturan aplikasi
            st.success(f"Model: {saved.get('model_name', '?')} · label: "
                       f"{saved.get('label_source', '?')} · {len(new_pred)} baris diprediksi")
            if "date" in new_pred.columns and new_pred["date"].notna().any():
                nd = date_options(new_pred["date"])
                sel2 = pd.Timestamp(st.selectbox("Tanggal sesi", nd, format_func=fs.format_tanggal,
                                                 key="saved_date"))
                render_board(new_pred[new_pred["date"] == sel2], f"model_{sel2:%Y-%m-%d}",
                             f"Sesi {fs.format_tanggal(sel2)}")
            else:
                render_board(new_pred.tail(30), "model_terbaru", "30 baris terakhir")
        except Exception as e:  # noqa: BLE001
            apply_config(cfg)
            st.error(f"Gagal memprediksi: {e}")

# =============================================================================
# TAB 5 — PANDUAN
# =============================================================================
with tab_help:
    th = fs.STATUS_THRESHOLDS
    st.markdown(f"""
### Cara pakai
1. **Sidebar → Sumber data.** Upload export tracker (CSV/Excel) atau coba *Data demo*.
2. **📋 Data & Kolom.** Pastikan tiap fitur terpetakan ke kolom yang benar.
   Kolom yang tidak dimiliki boleh dibiarkan kosong.
3. **🧠 Training.** Pilih sesi yang ingin diprediksi, lalu klik *Latih model*.
4. **🔋 Stamina Board.** Lihat sisa stamina tiap pemain; unduh CSV/PNG untuk pelatih.

### Format data
- 1 baris = 1 pemain × 1 sesi. Kalau export berisi baris per drill/periode,
  filter dulu hanya baris **total sesi**.
- Durasi boleh `hh:mm:ss`, `mm:ss`, atau angka (atur satuannya di *Format data*).
- Kolom **tanggal** dan **nama pemain** sangat disarankan: dipakai untuk ACWR,
  perbandingan ke riwayat pemain, dan split latih/uji berbasis waktu.

### Status
| Status | Stamina | Arti untuk pelatih |
|---|---|---|
| ✔ Siap | ≥ {th['SIAP']}% | Bisa main / latihan penuh |
| ! Pantau | {th['PANTAU']}–{th['SIAP'] - 1}% | Pertimbangkan pembatasan menit / intensitas |
| ✖ Rotasi | < {th['PANTAU']}% | Prioritas istirahat / rotasi |

### Tentang label
Selama belum ada label asli, aplikasi membuat **label sintetis** dari Player Load,
Heart Rate band 4–5, Distance, dan Accel/Decel (bobotnya bisa diatur di sidebar).
Karena label dibuat dari fitur yang sama dengan input model, akurasi tinggi
**belum** membuktikan model memprediksi kelelahan nyata. Langkah berikutnya:
kumpulkan **RPE** (skala Borg 0–10) tiap pemain ±30 menit setelah sesi, lalu
pilih kolom itu sebagai *Kolom label asli* di tab Data & Kolom.

### Batasan
- Stamina di sini adalah kondisi **setelah sesi**, bukan *live* selama pertandingan.
- Ini purwarupa riset, bukan alat diagnosis medis. Keputusan rotasi tetap di
  tangan pelatih & tim medis.
""")
