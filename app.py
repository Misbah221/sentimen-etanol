"""
app.py
=======
Aplikasi Analisis Sentimen Etanol sebagai Bahan Bakar Kendaraan
Metode: Lexicon-Based Labeling + Naive Bayes Multinomial (TF-IDF)

Framework : Streamlit
Bahasa    : Indonesia
Versi     : 5.0 — Responsive + Fitur Lengkap

Fitur baru:
  - Responsive mobile (sidebar hamburger)
  - Progress bar antar tahapan
  - Filter & search tabel hasil
  - Word cloud per kelas sentimen
  - Export laporan ke PDF
"""

import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

from modules.export_pdf import buat_pdf
from modules.labeling import label_text
from modules.modeling import get_top_words, train_model
from modules.preprocessing import clean_text
from modules.visualization import (
    plot_score_histogram,
    plot_sentiment_distribution,
    plot_top_words,
)

# ── Warna sentimen ────────────────────────────────────────────────────────────
WARNA_SENTIMEN = {
    "positif": "#15803D",
    "negatif": "#B91C1C",
    "netral":  "#4B5563",
}

# ===========================================================================
# KONFIGURASI HALAMAN
# ===========================================================================

st.set_page_config(
    page_title="Analisis Sentimen Etanol",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",   # default collapsed → hamburger di mobile
)

css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

os.makedirs("outputs", exist_ok=True)

# ===========================================================================
# SESSION STATE
# ===========================================================================

defaults = {
    "df":           None,
    "df_processed": None,
    "df_labeled":   None,
    "model_result": None,
    "text_col":     None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ===========================================================================
# HELPER: PROGRESS BAR TAHAPAN
# ===========================================================================

def _render_progress():
    """Tampilkan progress bar 4 tahapan di bagian atas halaman."""
    tahapan = [
        ("Dataset",       st.session_state.df is not None),
        ("Preprocessing", st.session_state.df_processed is not None),
        ("Pelabelan",     st.session_state.df_labeled is not None),
        ("Model",         st.session_state.model_result is not None),
    ]
    selesai = sum(1 for _, d in tahapan if d)
    pct     = selesai / len(tahapan)

    st.progress(pct, text=f"Pipeline: {selesai} dari {len(tahapan)} tahapan selesai")

    cols = st.columns(len(tahapan))
    for col, (nama, done) in zip(cols, tahapan):
        warna  = "#276749" if done else "#A0AEC0"
        simbol = "&#10003;" if done else "&#9675;"
        col.markdown(
            f'<div style="text-align:center;font-size:0.72rem;font-weight:600;'
            f'color:{warna};padding:4px 0;">{simbol} {nama}</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# HELPER: WORD CLOUD PER KELAS
# ===========================================================================

def _plot_wordcloud(teks_series: pd.Series, label: str) -> plt.Figure:
    """Buat word cloud dari seri teks untuk satu kelas sentimen."""
    warna = WARNA_SENTIMEN.get(label, "#4B5563")
    gabung = " ".join(teks_series.dropna().astype(str).tolist())
    if not gabung.strip():
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "Tidak cukup data", ha="center", va="center",
                fontsize=10, color="#A0AEC0")
        ax.axis("off")
        return fig

    wc = WordCloud(
        width=700, height=340,
        background_color="white",
        max_words=80,
        color_func=lambda *a, **kw: warna,
        prefer_horizontal=0.85,
        collocations=False,
    ).generate(gabung)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0.5)
    return fig

# ===========================================================================
# SIDEBAR
# ===========================================================================

with st.sidebar:
    st.title("Analisis Sentimen Etanol")
    st.caption("Bahan Bakar Kendaraan")
    st.divider()

    st.subheader("Unggah Dataset")
    uploaded_file = st.file_uploader(
        "Format file: CSV",
        type=["csv"],
        label_visibility="collapsed",
        help="Unggah file CSV yang memuat kolom teks komentar atau ulasan.",
    )

    if uploaded_file is not None:
        df_raw = pd.read_csv(uploaded_file)
        st.session_state.df = df_raw
        st.success(f"Dataset dimuat: {len(df_raw):,} baris, {len(df_raw.columns)} kolom.")

        st.subheader("Pilih Kolom Teks")
        text_col = st.selectbox(
            "Kolom teks",
            options=df_raw.columns.tolist(),
            label_visibility="collapsed",
        )
        st.session_state.text_col = text_col

    st.divider()

    st.subheader("Panduan Penggunaan")
    st.markdown("""
1. Unggah dataset dalam format CSV
2. Pilih kolom teks yang akan dianalisis
3. Jalankan proses preprocessing data
4. Jalankan pelabelan sentimen otomatis
5. Latih model klasifikasi
6. Unduh hasil dataset berlabel
""")

    st.divider()

    # Status pipeline di sidebar
    st.subheader("Status Pipeline")
    status_items = {
        "Dataset":       st.session_state.df is not None,
        "Preprocessing": st.session_state.df_processed is not None,
        "Pelabelan":     st.session_state.df_labeled is not None,
        "Model":         st.session_state.model_result is not None,
    }
    for nama, done in status_items.items():
        warna  = "#276749" if done else "#A0AEC0"
        simbol = "&#10003;" if done else "&#9675;"
        keterangan = "Selesai" if done else "Belum"
        st.markdown(
            f'<span style="color:{warna};font-size:0.8rem;font-weight:600;">'
            f'{simbol} {nama}</span>'
            f'<span style="color:#A0AEC0;font-size:0.8rem;"> — {keterangan}</span>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.caption("Skripsi — Analisis Sentimen — 2025")

# ===========================================================================
# MAIN — HEADER
# ===========================================================================

st.title("Analisis Sentimen Etanol sebagai Bahan Bakar Kendaraan")
st.write(
    "Aplikasi ini digunakan untuk menganalisis sentimen masyarakat terhadap kebijakan "
    "pencampuran etanol pada bahan bakar menggunakan pendekatan *lexicon-based* dan "
    "metode klasifikasi **Naive Bayes Multinomial**."
)

# Badge metode
st.markdown(
    """
    <div style="display:flex;gap:8px;margin:0.4rem 0 0.8rem;flex-wrap:wrap;">
        <span style="background:#EBF4FF;color:#2B6CB0;font-size:0.72rem;font-weight:700;
                     padding:3px 10px;border-radius:20px;border:1px solid #BEE3F8;">
            Lexicon-Based
        </span>
        <span style="background:#E6FFFA;color:#276749;font-size:0.72rem;font-weight:700;
                     padding:3px 10px;border-radius:20px;border:1px solid #9AE6B4;">
            Naive Bayes Multinomial
        </span>
        <span style="background:#FFF5F5;color:#9B2C2C;font-size:0.72rem;font-weight:700;
                     padding:3px 10px;border-radius:20px;border:1px solid #FEB2B2;">
            TF-IDF Vectorizer
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ── PROGRESS BAR ────────────────────────────────────────────────────────────
_render_progress()
st.divider()

# ── GUARD: dataset belum diunggah ───────────────────────────────────────────
if st.session_state.df is None:
    st.info("Silakan unggah dataset CSV terlebih dahulu melalui menu di sisi kiri (ikon panah kiri atas).")
    st.stop()

df       = st.session_state.df
text_col = st.session_state.text_col

# ===========================================================================
# SECTION 1 — DATASET
# ===========================================================================

st.header("1. Dataset")

col_a, col_b, col_c = st.columns(3)
col_a.metric("Total Baris",  f"{len(df):,}")
col_b.metric("Total Kolom",  len(df.columns))
col_c.metric("Kolom Teks",   text_col)

st.caption("Tabel 1. Pratinjau Dataset (10 baris pertama)")
st.dataframe(df.head(10), use_container_width=True)
st.divider()

# ===========================================================================
# SECTION 2 — PREPROCESSING
# ===========================================================================

st.header("2. Preprocessing Data")
st.write(
    "Tahapan pembersihan teks yang diterapkan: "
    "(1) *case folding* — seluruh teks diubah menjadi huruf kecil; "
    "(2) penghapusan URL, mention, dan tagar; "
    "(3) penghapusan karakter non-alfabet dan normalisasi spasi."
)

if st.button("Jalankan Preprocessing", key="btn_preprocess"):
    with st.spinner("Memproses teks..."):
        df_proc = df.copy()
        df_proc["clean_text"] = df_proc[text_col].apply(clean_text)
        st.session_state.df_processed = df_proc
    st.success(f"Preprocessing selesai. {len(df_proc):,} baris teks telah diproses.")
    st.rerun()

if st.session_state.df_processed is not None:
    df_proc = st.session_state.df_processed
    st.caption("Tabel 2. Hasil Preprocessing Teks (10 baris pertama)")
    st.dataframe(df_proc[[text_col, "clean_text"]].head(10), use_container_width=True)

st.divider()

if st.session_state.df_processed is None:
    st.warning("Proses preprocessing belum dijalankan. Jalankan terlebih dahulu sebelum melanjutkan.")
    st.stop()

df_proc = st.session_state.df_processed

# ===========================================================================
# SECTION 3 — PELABELAN SENTIMEN
# ===========================================================================

st.header("3. Pelabelan Sentimen")
st.write(
    "Pelabelan dilakukan secara otomatis menggunakan pendekatan *lexicon-based*. "
    "Frasa (*multi-word phrase*) dievaluasi lebih dahulu dibandingkan kata tunggal. "
    "Sistem mendukung deteksi negasi dan intensifier. "
    "Teks pendek tanpa kata sentimen dikategorikan sebagai netral."
)

if st.button("Jalankan Pelabelan Sentimen", key="btn_label"):
    with st.spinner("Melakukan pelabelan..."):
        results              = df_proc["clean_text"].apply(label_text)
        df_labeled           = df_proc.copy()
        df_labeled["sentiment_score"] = results.apply(lambda x: x["sentiment_score"])
        df_labeled["label"]           = results.apply(lambda x: x["label"])
        st.session_state.df_labeled   = df_labeled
    st.success(f"Pelabelan selesai. {len(df_labeled):,} baris data telah diberi label.")
    st.rerun()

if st.session_state.df_labeled is not None:
    df_labeled = st.session_state.df_labeled
    st.caption("Tabel 3. Hasil Pelabelan Sentimen (15 baris pertama)")
    st.dataframe(
        df_labeled[["clean_text", "sentiment_score", "label"]].head(15),
        use_container_width=True,
    )

st.divider()

if st.session_state.df_labeled is None:
    st.warning("Pelabelan sentimen belum dijalankan. Jalankan terlebih dahulu sebelum melanjutkan.")
    st.stop()

df_labeled = st.session_state.df_labeled

# ===========================================================================
# SECTION 4 — DISTRIBUSI SENTIMEN
# ===========================================================================

st.header("4. Distribusi Sentimen")

counts = df_labeled["label"].value_counts()
badge_cfg = {
    "positif": ("#F0FFF4", "#276749", "#9AE6B4"),
    "negatif": ("#FFF5F5", "#9B2C2C", "#FEB2B2"),
    "netral":  ("#F7FAFC", "#4A5568", "#CBD5E0"),
}
badge_html = '<div style="display:flex;gap:10px;margin:0.4rem 0 1rem;flex-wrap:wrap;">'
for lbl in ["positif", "negatif", "netral"]:
    if lbl in counts:
        bg, txt, bdr = badge_cfg[lbl]
        pct = counts[lbl] / len(df_labeled) * 100
        badge_html += (
            f'<div style="background:{bg};border:1px solid {bdr};border-radius:10px;'
            f'padding:8px 16px;min-width:110px;">'
            f'<div style="font-size:0.68rem;font-weight:700;text-transform:uppercase;'
            f'letter-spacing:0.5px;color:{txt};">{lbl.capitalize()}</div>'
            f'<div style="font-size:1.5rem;font-weight:700;color:{txt};">{counts[lbl]:,}</div>'
            f'<div style="font-size:0.72rem;color:{txt};opacity:0.8;">{pct:.1f}%</div>'
            f'</div>'
        )
badge_html += '</div>'
st.markdown(badge_html, unsafe_allow_html=True)

col_chart, col_hist = st.columns(2)
with col_chart:
    st.caption("Gambar 1. Distribusi Frekuensi Label Sentimen")
    st.pyplot(plot_sentiment_distribution(df_labeled["label"]), use_container_width=True)

with col_hist:
    st.caption("Gambar 2. Distribusi Skor Sentimen")
    st.pyplot(plot_score_histogram(df_labeled["sentiment_score"]), use_container_width=True)

st.caption("Tabel 4. Ringkasan Distribusi Label")
dist_df = df_labeled["label"].value_counts().reset_index()
dist_df.columns = ["Label Sentimen", "Jumlah Data"]
dist_df["Persentase (%)"] = (dist_df["Jumlah Data"] / len(df_labeled) * 100).round(2)
st.dataframe(dist_df, use_container_width=True, hide_index=True)

if counts.get("positif", 0) < 5:
    st.info(
        "Catatan: Jumlah data berlabel positif sangat sedikit. "
        "Kondisi ini mencerminkan distribusi asli data dan tidak memerlukan koreksi paksa."
    )

st.divider()

# ===========================================================================
# SECTION 5 — STATISTIK RINGKASAN & WORD CLOUD  ← FITUR BARU
# ===========================================================================

st.header("5. Statistik Ringkasan dan Word Cloud")
st.write(
    "Kata-kata paling sering muncul pada setiap kelas sentimen divisualisasikan "
    "menggunakan *word cloud*. Ukuran kata mencerminkan frekuensi kemunculannya "
    "dalam korpus teks berlabel."
)

label_tersedia = [l for l in ["positif", "netral", "negatif"] if l in df_labeled["label"].values]
wc_cols = st.columns(len(label_tersedia))
for col, lbl in zip(wc_cols, label_tersedia):
    with col:
        teks_kelas = df_labeled.loc[df_labeled["label"] == lbl, "clean_text"]
        st.caption(f"Gambar 3{['a','b','c'][label_tersedia.index(lbl)]}. Word Cloud — {lbl.capitalize()}")
        st.pyplot(_plot_wordcloud(teks_kelas, lbl), use_container_width=True)

# Statistik teks ringkas
st.markdown("**Statistik Teks per Kelas:**")
stat_rows = []
for lbl in label_tersedia:
    sub = df_labeled.loc[df_labeled["label"] == lbl, "clean_text"].dropna()
    panjang = sub.str.split().str.len()
    stat_rows.append({
        "Label":              lbl.capitalize(),
        "Jumlah Data":        f"{len(sub):,}",
        "Rata-rata Kata":     f"{panjang.mean():.1f}",
        "Kata Terpanjang":    f"{panjang.max()}",
        "Kata Terpendek":     f"{panjang.min()}",
    })
st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)

st.divider()

# ===========================================================================
# SECTION 6 — PELATIHAN MODEL
# ===========================================================================

st.header("6. Pelatihan Model")

st.markdown(
    """
    <div style="background:#EBF4FF;border-left:4px solid #2B6CB0;border-radius:0 8px 8px 0;
                padding:0.85rem 1rem;margin:0.4rem 0 0.9rem;font-size:0.84rem;color:#2D3748;
                line-height:1.8;">
        <strong>Konfigurasi Pipeline:</strong><br>
        TF-IDF Vectorizer &mdash; <code>max_features=5000</code>, <code>ngram_range=(1,2)</code><br>
        Multinomial Naive Bayes &mdash; Laplace smoothing <code>alpha=1.0</code><br>
        Pembagian data &mdash; 80% latih / 20% uji, stratifikasi kelas
    </div>
    """,
    unsafe_allow_html=True,
)

if st.button("Latih Model Klasifikasi", key="btn_train"):
    if df_labeled["label"].nunique() < 2:
        st.warning("Dataset harus memiliki minimal 2 kelas sentimen untuk proses pelatihan.")
    else:
        with st.spinner("Melatih model Naive Bayes..."):
            result = train_model(
                df_labeled["clean_text"].tolist(),
                df_labeled["label"].tolist(),
            )
            st.session_state.model_result = result
        st.success("Pelatihan model selesai.")
        st.rerun()

st.divider()

# ===========================================================================
# SECTION 7 — HASIL ANALISIS
# ===========================================================================

st.header("7. Hasil Analisis")

if st.session_state.model_result is None:
    st.info("Pelatihan model belum dijalankan. Jalankan proses pelatihan terlebih dahulu.")
else:
    result  = st.session_state.model_result
    acc_pct = result["accuracy"] * 100
    n_train = int(len(df_labeled) * 0.8)
    n_test  = int(len(df_labeled) * 0.2)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Akurasi Data Uji", f"{acc_pct:.2f}%")
    col_m2.metric("Data Latih (80%)", f"{n_train:,}")
    col_m3.metric("Data Uji (20%)",   f"{n_test:,}")

    with st.expander("Lihat Classification Report — Precision, Recall, F1-Score"):
        st.code(result["report"], language="text")

    st.write(
        "Kata-kata berikut memiliki bobot log-probabilitas tertinggi pada masing-masing "
        "kelas berdasarkan distribusi TF-IDF dalam model Naive Bayes."
    )

    top_words_dict = get_top_words(result["model"], result["vectorizer"], n=15)
    figs           = plot_top_words(top_words_dict)
    fig_cols       = st.columns(len(figs))
    for i, (lbl, fig) in enumerate(figs.items()):
        with fig_cols[i]:
            st.caption(f"Gambar {4 + i}. Kata Dominan — Kelas {lbl.capitalize()}")
            st.pyplot(fig, use_container_width=True)

st.divider()

# ===========================================================================
# SECTION 8 — FILTER & SEARCH TABEL HASIL  ← FITUR BARU
# ===========================================================================

st.header("8. Filter dan Telusuri Hasil Pelabelan")
st.write(
    "Gunakan filter di bawah untuk menelusuri dan mengeksplorasi data hasil pelabelan "
    "secara interaktif."
)

output_cols    = [text_col, "clean_text", "sentiment_score", "label"]
available_cols = [c for c in output_cols if c in df_labeled.columns]
df_output      = df_labeled[available_cols].copy()

# ── Baris filter ─────────────────────────────────────────────────────────────
fcol1, fcol2, fcol3 = st.columns([2, 1, 1])

with fcol1:
    kata_cari = st.text_input(
        "Cari kata dalam teks",
        placeholder="Ketik kata kunci...",
        label_visibility="collapsed",
    )

with fcol2:
    semua_label = ["Semua"] + sorted(df_output["label"].unique().tolist())
    filter_label = st.selectbox(
        "Filter label",
        options=semua_label,
        label_visibility="collapsed",
    )

with fcol3:
    min_skor = float(df_output["sentiment_score"].min())
    max_skor = float(df_output["sentiment_score"].max())
    rentang_skor = st.slider(
        "Rentang skor sentimen",
        min_value=min_skor,
        max_value=max_skor,
        value=(min_skor, max_skor),
        step=0.5,
        label_visibility="collapsed",
    )

# ── Terapkan filter ───────────────────────────────────────────────────────────
df_filter = df_output.copy()

if kata_cari:
    mask = (
        df_filter["clean_text"].str.contains(kata_cari, case=False, na=False) |
        df_filter[text_col].str.contains(kata_cari, case=False, na=False)
    )
    df_filter = df_filter[mask]

if filter_label != "Semua":
    df_filter = df_filter[df_filter["label"] == filter_label]

df_filter = df_filter[
    (df_filter["sentiment_score"] >= rentang_skor[0]) &
    (df_filter["sentiment_score"] <= rentang_skor[1])
]

# ── Ringkasan hasil filter ────────────────────────────────────────────────────
st.markdown(
    f'<div style="font-size:0.78rem;color:#718096;margin:0.3rem 0 0.5rem;">'
    f'Menampilkan <strong style="color:#2D3748;">{len(df_filter):,}</strong> dari '
    f'<strong style="color:#2D3748;">{len(df_output):,}</strong> baris data.'
    f'</div>',
    unsafe_allow_html=True,
)

tab_tabel, tab_ringkasan = st.tabs(["Tabel Data", "Ringkasan Filter"])

with tab_tabel:
    st.caption("Hasil Filter — dapat digulir secara horizontal di perangkat mobile")
    st.dataframe(df_filter, use_container_width=True, hide_index=True)

with tab_ringkasan:
    if len(df_filter) > 0:
        dist_filter = df_filter["label"].value_counts().reset_index()
        dist_filter.columns = ["Label", "Jumlah"]
        dist_filter["Persen (%)"] = (dist_filter["Jumlah"] / len(df_filter) * 100).round(2)
        st.dataframe(dist_filter, use_container_width=True, hide_index=True)

        skor_stats = df_filter["sentiment_score"].describe().round(2)
        st.caption("Statistik skor sentimen pada data yang difilter:")
        st.dataframe(skor_stats.to_frame("Nilai"), use_container_width=True)
    else:
        st.info("Tidak ada data yang sesuai dengan filter yang dipilih.")

st.divider()

# ===========================================================================
# SECTION 9 — UNDUH DATASET & EKSPOR PDF  ← FITUR BARU
# ===========================================================================

st.header("9. Unduh dan Ekspor Hasil")

output_path = os.path.join("outputs", "dataset_sentiment_result.csv")
df_output.to_csv(output_path, index=False)
csv_bytes = df_output.to_csv(index=False).encode("utf-8")

# ── Tombol unduh ──────────────────────────────────────────────────────────────
col_csv, col_pdf, col_prev = st.columns([1, 1, 2])

with col_csv:
    st.markdown("**Unduh Dataset (CSV)**")
    st.write("File CSV berisi seluruh hasil pelabelan.")
    st.download_button(
        label="Unduh Dataset CSV",
        data=csv_bytes,
        file_name="dataset_sentiment_result.csv",
        mime="text/csv",
        key="dl_csv",
    )

with col_pdf:
    st.markdown("**Ekspor Laporan (PDF)**")
    st.write("Laporan ringkas siap cetak format A4.")

    # Siapkan data PDF
    dist_dict = df_labeled["label"].value_counts().to_dict()
    model_res = st.session_state.model_result

    pdf_bytes = buat_pdf(
        judul_skripsi="Analisis Sentimen Etanol sebagai Bahan Bakar Kendaraan",
        nama_file_data=getattr(uploaded_file, "name", "dataset.csv")
                       if "uploaded_file" in dir() else "dataset.csv",
        n_rows=len(df_labeled),
        n_cols=len(df_labeled.columns),
        kolom_teks=text_col,
        dist_label=dist_dict,
        sampel_df=df_output[available_cols].head(10),
        akurasi=model_res["accuracy"]  if model_res else None,
        n_latih=int(len(df_labeled)*0.8) if model_res else None,
        n_uji=int(len(df_labeled)*0.2)   if model_res else None,
        laporan_klasifikasi=model_res["report"] if model_res else None,
    )

    st.download_button(
        label="Ekspor Laporan PDF",
        data=pdf_bytes,
        file_name="laporan_sentimen_etanol.pdf",
        mime="application/pdf",
        key="dl_pdf",
    )

with col_prev:
    st.caption("Tabel 5. Pratinjau Dataset Hasil (10 baris pertama)")
    st.dataframe(df_output.head(10), use_container_width=True)

# ===========================================================================
# FOOTER
# ===========================================================================

st.divider()
st.caption(
    "Analisis Sentimen Etanol sebagai Bahan Bakar Kendaraan "
    "— Metode: Lexicon-Based dan Naive Bayes Multinomial "
    "— Skripsi 2025"
)
