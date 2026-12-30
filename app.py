import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Konsumsi Listrik Tetouan", page_icon="⚡")


@st.cache_resource
def muat_model():
    path_model = Path(__file__).parent / "model_terbaik.pkl"
    if not path_model.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {path_model.name}")
    return joblib.load(path_model)


try:
    paket = muat_model()
except FileNotFoundError as exc:
    st.error(f"Model belum tersedia. Pastikan model_terbaik.pkl berada di folder yang sama dengan app.py. Detail: {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Model gagal dimuat. Periksa file model dan kecocokan versi library. Detail: {exc}")
    st.stop()

st.title("⚡ Estimasi & Prediksi Konsumsi Listrik Zona 1")
st.caption(f"Model: {paket['nama']} | Data latih: Kota Tetouan, 2017")

kiri, kanan = st.columns(2)
with kiri:
    tanggal = st.date_input("Tanggal", dt.date(2017, 6, 15))
    waktu = st.time_input("Jam", dt.time(19, 0), step=600)
    suhu = st.slider("Suhu (°C)", 3.0, 41.0, 19.0)
    lembap = st.slider("Kelembapan (%)", 11.0, 95.0, 68.0)
with kanan:
    angin = st.slider("Kecepatan angin", 0.0, 6.5, 2.0)
    gdf = st.number_input("General diffuse flows", 0.0, 1200.0, 100.0)
    df_flow = st.number_input("Diffuse flows", 0.0, 950.0, 50.0)

if st.button("Hitung", type="primary"):
    jam = waktu.hour + waktu.minute / 60
    X = pd.DataFrame([{
        "Temperature": suhu, "Humidity": lembap, "WindSpeed": angin,
        "GeneralDiffuseFlows": gdf, "DiffuseFlows": df_flow,
        "jam_sin": np.sin(2 * np.pi * jam / 24),
        "jam_cos": np.cos(2 * np.pi * jam / 24),
        "hari": tanggal.weekday(), "bulan": tanggal.month,
    }])[paket["fitur"]]
    try:
        hasil = paket["model"].predict(X)[0]
        st.metric("Estimasi konsumsi Zona 1", f"{hasil:,.0f}")
    except Exception as exc:
        st.error(f"Prediksi gagal dilakukan. Periksa fitur dan versi model. Detail: {exc}")

u = paket["uji"]
st.divider()
st.write(f"Skor evaluasi data uji berurutan waktu: MAE {u['MAE']:,.0f}, "
         f"RMSE {u['RMSE']:,.0f}, R² {u['R2']:.3f}")
st.caption(
    "Skor di atas dihitung dari model evaluasi yang dilatih menggunakan 85% "
    "data awal. Model yang digunakan aplikasi dilatih ulang menggunakan seluruh "
    "data, sehingga skor tersebut bukan pengukuran langsung model aplikasi. "
    "Untuk tanggal di luar 2017, hasil hanya bersifat perkiraan kasar. "
    "Nilai cuaca masa depan harus diisi dari prakiraan cuaca."
)
