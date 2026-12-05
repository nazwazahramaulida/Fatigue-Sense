# FatigueSense (AI-Fatigue)

Aplikasi web purwarupa untuk memprediksi **sisa stamina pemain sepak bola (0–100%)**
dari metrik GPS tracker (mis. Catapult), ditampilkan sebagai *Stamina Board* ala game
agar pelatih fisik cepat melihat siapa yang perlu rotasi.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Aplikasi web (Streamlit), berisi UI saja |
| `fatiguesense.py` | Seluruh logika ML: preprocessing, label, training, prediksi. Bisa juga dijalankan sendiri lewat terminal |
| `requirements.txt` | Daftar library |
| `.streamlit/config.toml` | Tema gelap & batas upload |

## Menjalankan di komputer sendiri

```bash
# (disarankan) buat virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

## Alur pemakaian

1. **Sidebar → Sumber data**: pilih *Data demo* atau upload export tracker (CSV/Excel).
2. **📋 Data & Kolom**: cek pemetaan kolom (otomatis, bisa diubah manual).
3. **🧠 Training**: pilih sesi yang ingin diprediksi → *Latih model*.
   Model hanya dilatih dengan sesi **sebelum** tanggal itu.
4. **🔋 Stamina Board**: kartu stamina tiap pemain + riwayat per pemain;
   unduh CSV/PNG.
5. **🔮 Model Tersimpan**: pakai file `.joblib` hasil unduhan untuk data sesi baru.

## Online gratis (Streamlit Community Cloud)

1. Upload folder ini ke repository GitHub (boleh private).
2. Buka https://share.streamlit.io → **Create app** → pilih repo, branch, dan file `app.py`.
3. Klik **Deploy**. Kamu akan mendapat link yang bisa dibuka pelatih/dosen dari HP.

> Data yang di-upload diproses di server tempat aplikasi berjalan. Untuk data pemain
> sungguhan, pertimbangkan menjalankan secara lokal atau memakai repo/app private.

## Mode terminal (tanpa UI)

```bash
python fatiguesense.py                         # demo
python fatiguesense.py --data data_tim.csv     # data asli
```

## Catatan penting

- **Label sintetis bukan ground truth.** Selama belum ada label asli, target "stamina %"
  dibuat dari Player Load, Heart Rate, Distance, dan Accel/Decel, yaitu fitur yang juga
  dipakai sebagai input model. Skor tinggi (R² ~0,97) hanya membuktikan pipeline berjalan.
  Untuk validasi, kumpulkan **RPE (Borg CR-10)** ±30 menit setelah sesi, lalu pilih
  sebagai *Kolom label asli* di aplikasi.
- Stamina yang diprediksi adalah kondisi **setelah sesi**, bukan *live* selama pertandingan.
- Purwarupa riset, bukan alat diagnosis medis.
