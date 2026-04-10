"""
modules/visualization.py
=========================
Modul visualisasi untuk analisis sentimen.

Tema: akademik — putih, abu-abu, dengan aksen warna standar.
    - netral  → abu-abu  (#6B7280)
    - negatif → merah    (#B91C1C)
    - positif → hijau    (#15803D)

Library: Matplotlib

Author  : Skripsi Analisis Sentimen Etanol
Version : 2.1
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np

# Palet warna standar — sesuai konvensi akademik
COLOR_PALETTE = {
    "positif": "#15803D",   # hijau tua
    "negatif": "#B91C1C",   # merah tua
    "netral":  "#4B5563",   # abu-abu gelap
    "default": "#9CA3AF",
}

# Konfigurasi matplotlib global — font tanpa serif agar bersih di layar
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
    "axes.titlecolor":   "#1a1a1a",
    "axes.labelsize":    9,
    "axes.labelcolor":   "#4a5568",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.edgecolor":    "#d1d5db",
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "grid.color":        "#e5e7eb",
    "grid.linewidth":    0.6,
})


def plot_sentiment_distribution(label_series: pd.Series) -> plt.Figure:
    """
    Bar chart distribusi frekuensi label sentimen.

    Parameters
    ----------
    label_series : pd.Series
        Kolom label dari DataFrame.

    Returns
    -------
    plt.Figure
    """
    counts = label_series.value_counts()
    order  = [l for l in ["positif", "netral", "negatif"] if l in counts.index]
    counts = counts.reindex(order)
    colors = [COLOR_PALETTE.get(l, COLOR_PALETTE["default"]) for l in counts.index]

    fig, ax = plt.subplots(figsize=(6, 3.8))

    bars = ax.bar(
        counts.index, counts.values,
        color=colors, width=0.45,
        edgecolor="white", linewidth=0.8,
    )

    # Label nilai di atas bar
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + counts.max() * 0.02,
            f"{int(h):,}",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold", color="#1a1a1a",
        )

    ax.set_title("Distribusi Label Sentimen", pad=10)
    ax.set_xlabel("Label Sentimen")
    ax.set_ylabel("Jumlah Data")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Ganti label sumbu X agar kapital
    ax.set_xticks(range(len(counts.index)))
    ax.set_xticklabels([l.capitalize() for l in counts.index], fontsize=9)

    plt.tight_layout(pad=1.5)
    return fig


def plot_top_words(top_words_dict: dict) -> dict:
    """
    Bar chart horizontal: kata dengan bobot tertinggi per kelas sentimen.

    Parameters
    ----------
    top_words_dict : dict
        Output dari modeling.get_top_words().
        Format: { "nama_kelas": [("kata", skor), ...] }

    Returns
    -------
    dict
        { "nama_kelas": plt.Figure }
    """
    figures = {}

    for label, word_score_pairs in top_words_dict.items():
        words  = [p[0] for p in word_score_pairs]
        scores = [p[1] for p in word_score_pairs]
        color  = COLOR_PALETTE.get(label, COLOR_PALETTE["default"])

        fig, ax = plt.subplots(figsize=(6, 4.5))

        y_pos = np.arange(len(words))
        ax.barh(y_pos, scores, color=color, alpha=0.85, edgecolor="white", linewidth=0.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=8.5)
        ax.invert_yaxis()

        ax.set_title(f"Kata Dominan — Kelas {label.capitalize()}", pad=10)
        ax.set_xlabel("Log-Probabilitas (TF-IDF)")
        ax.xaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

        plt.tight_layout(pad=1.5)
        figures[label] = fig

    return figures


def plot_score_histogram(score_series: pd.Series) -> plt.Figure:
    """
    Histogram distribusi skor sentimen numerik.

    Parameters
    ----------
    score_series : pd.Series
        Kolom sentiment_score dari DataFrame.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(6, 3.8))

    ax.hist(
        score_series, bins=20,
        color="#4B5563", edgecolor="white",
        linewidth=0.6, alpha=0.85,
    )
    ax.axvline(0, color="#B91C1C", linestyle="--", linewidth=1.2, label="Batas Netral (skor = 0)")

    ax.set_title("Distribusi Skor Sentimen", pad=10)
    ax.set_xlabel("Skor Sentimen")
    ax.set_ylabel("Frekuensi")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(fontsize=8, framealpha=0.7)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout(pad=1.5)
    return fig
