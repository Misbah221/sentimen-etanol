"""
modules/export_pdf.py
======================
Modul ekspor hasil analisis sentimen ke PDF menggunakan ReportLab.

Menghasilkan laporan ringkas berisi:
- Ringkasan dataset
- Distribusi label sentimen
- Metrik akurasi model (jika tersedia)
- Tabel sampel data berlabel
"""

import io
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


# ── Palet warna akademik ──────────────────────────────────────────────────────
BIRU      = colors.HexColor("#2B6CB0")
BIRU_MUDA = colors.HexColor("#EBF4FF")
HIJAU     = colors.HexColor("#276749")
MERAH     = colors.HexColor("#9B2C2C")
ABU       = colors.HexColor("#4A5568")
ABU_MUDA  = colors.HexColor("#F7FAFC")
BORDER    = colors.HexColor("#E2E8F0")
HITAM     = colors.HexColor("#1A202C")


def _build_styles():
    base = getSampleStyleSheet()
    styles = {
        "judul": ParagraphStyle(
            "judul",
            parent=base["Normal"],
            fontSize=16,
            fontName="Helvetica-Bold",
            textColor=HITAM,
            spaceAfter=4,
            leading=20,
        ),
        "subjudul": ParagraphStyle(
            "subjudul",
            parent=base["Normal"],
            fontSize=10,
            fontName="Helvetica",
            textColor=ABU,
            spaceAfter=2,
        ),
        "section": ParagraphStyle(
            "section",
            parent=base["Normal"],
            fontSize=11,
            fontName="Helvetica-Bold",
            textColor=BIRU,
            spaceBefore=14,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontSize=9,
            fontName="Helvetica",
            textColor=ABU,
            leading=14,
            spaceAfter=4,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontSize=8,
            fontName="Helvetica-Oblique",
            textColor=ABU,
            spaceAfter=4,
        ),
        "kecil": ParagraphStyle(
            "kecil",
            parent=base["Normal"],
            fontSize=7.5,
            fontName="Helvetica",
            textColor=ABU,
        ),
        "footer": ParagraphStyle(
            "footer",
            parent=base["Normal"],
            fontSize=7.5,
            fontName="Helvetica",
            textColor=colors.HexColor("#A0AEC0"),
            alignment=TA_CENTER,
        ),
    }
    return styles


def buat_pdf(
    judul_skripsi: str,
    nama_file_data: str,
    n_rows: int,
    n_cols: int,
    kolom_teks: str,
    dist_label: dict,           # {"positif": 123, "negatif": 456, "netral": 78}
    sampel_df,                  # pd.DataFrame, max 10 baris
    akurasi: float | None = None,
    n_latih: int | None = None,
    n_uji: int | None = None,
    laporan_klasifikasi: str | None = None,
) -> bytes:
    """
    Buat laporan PDF analisis sentimen.

    Returns
    -------
    bytes
        Konten PDF dalam bytes, siap untuk st.download_button.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = _build_styles()
    W = A4[0] - 4.4 * cm   # lebar konten efektif
    story = []
    tgl   = datetime.now().strftime("%d %B %Y")

    # ── HEADER HALAMAN ─────────────────────────────────────────────────────
    story.append(Paragraph(judul_skripsi, styles["judul"]))
    story.append(Paragraph(
        f"Laporan Analisis Sentimen &nbsp;·&nbsp; Dicetak: {tgl}",
        styles["subjudul"],
    ))
    story.append(HRFlowable(width="100%", thickness=2, color=BIRU, spaceAfter=10))

    # ── SECTION 1: RINGKASAN DATASET ────────────────────────────────────────
    story.append(Paragraph("1. Ringkasan Dataset", styles["section"]))

    info_data = [
        ["Parameter", "Nilai"],
        ["Nama file",       nama_file_data],
        ["Total baris",     f"{n_rows:,}"],
        ["Total kolom",     str(n_cols)],
        ["Kolom teks",      kolom_teks],
        ["Tanggal analisis", tgl],
    ]
    t_info = Table(info_data, colWidths=[W * 0.38, W * 0.62])
    t_info.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), BIRU),
        ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0), 9),
        ("BACKGROUND",  (0, 1), (-1, -1), ABU_MUDA),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [ABU_MUDA, colors.white]),
        ("FONTNAME",    (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 1), (-1, -1), 9),
        ("FONTNAME",    (0, 1), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",   (0, 1), (0, -1), ABU),
        ("TEXTCOLOR",   (1, 1), (1, -1), HITAM),
        ("ALIGN",       (0, 0), (-1, -1), "LEFT"),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("ROWHEIGHT",   (0, 0), (-1, -1), 18),
        ("GRID",        (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(t_info)

    # ── SECTION 2: DISTRIBUSI SENTIMEN ──────────────────────────────────────
    story.append(Paragraph("2. Distribusi Label Sentimen", styles["section"]))

    total   = sum(dist_label.values()) or 1
    urutan  = ["positif", "netral", "negatif"]
    warna_badge = {"positif": HIJAU, "negatif": MERAH, "netral": ABU}

    dist_data = [["Label", "Jumlah Data", "Persentase (%)"]]
    for lbl in urutan:
        if lbl in dist_label:
            n   = dist_label[lbl]
            pct = n / total * 100
            dist_data.append([lbl.capitalize(), f"{n:,}", f"{pct:.2f}%"])

    t_dist = Table(dist_data, colWidths=[W * 0.35, W * 0.33, W * 0.32])
    dist_row_colors = []
    for i, lbl in enumerate(urutan, start=1):
        if lbl in dist_label:
            c = warna_badge.get(lbl, ABU)
            dist_row_colors.append(("TEXTCOLOR", (0, i), (0, i), c))
            dist_row_colors.append(("FONTNAME",  (0, i), (0, i), "Helvetica-Bold"))

    t_dist.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), BIRU),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [ABU_MUDA, colors.white]),
        ("ALIGN",        (1, 0), (-1, -1), "CENTER"),
        ("ALIGN",        (0, 0), (0, -1), "LEFT"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("ROWHEIGHT",    (0, 0), (-1, -1), 18),
        ("GRID",         (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
    ] + dist_row_colors))
    story.append(t_dist)

    # ── SECTION 3: HASIL MODEL ───────────────────────────────────────────────
    if akurasi is not None:
        story.append(Paragraph("3. Hasil Pelatihan Model", styles["section"]))
        story.append(Paragraph(
            f"Model Multinomial Naive Bayes dengan pipeline TF-IDF "
            f"(max_features=5000, ngram_range=(1,2)) menghasilkan akurasi "
            f"<b>{akurasi * 100:.2f}%</b> pada data uji. "
            f"Data latih: {n_latih:,} baris &nbsp;|&nbsp; Data uji: {n_uji:,} baris.",
            styles["body"],
        ))

        if laporan_klasifikasi:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Classification Report:", styles["caption"]))
            # Bungkus dalam tabel agar terlihat seperti kode
            cr_lines = laporan_klasifikasi.strip().split("\n")
            cr_data  = [[Paragraph(line.replace(" ", "&nbsp;"), ParagraphStyle(
                "mono",
                fontName="Courier",
                fontSize=7.5,
                textColor=HITAM,
                leading=11,
            ))] for line in cr_lines]
            t_cr = Table(cr_data, colWidths=[W])
            t_cr.setStyle(TableStyle([
                ("BACKGROUND",  (0, 0), (-1, -1), ABU_MUDA),
                ("GRID",        (0, 0), (-1, -1), 0.3, BORDER),
                ("TOPPADDING",  (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(t_cr)

    # ── SECTION 4: SAMPEL DATA BERLABEL ─────────────────────────────────────
    n_section = 4 if akurasi is not None else 3
    story.append(Paragraph(f"{n_section}. Sampel Data Berlabel", styles["section"]))
    story.append(Paragraph(
        f"Tabel berikut menampilkan {min(10, len(sampel_df))} baris pertama "
        "dari dataset hasil pelabelan.",
        styles["body"],
    ))

    cols    = list(sampel_df.columns)
    s_data  = [cols]
    for _, row in sampel_df.head(10).iterrows():
        s_data.append([str(v)[:60] for v in row.values])

    n_cols_t = len(cols)
    col_w    = W / n_cols_t
    col_widths_t = [col_w] * n_cols_t

    t_sampel = Table(s_data, colWidths=col_widths_t, repeatRows=1)
    sampel_row_styles = []
    for i in range(1, len(s_data)):
        row_vals = s_data[i]
        for j, v in enumerate(row_vals):
            v_lower = str(v).lower()
            if v_lower == "positif":
                sampel_row_styles.append(("TEXTCOLOR", (j, i), (j, i), HIJAU))
                sampel_row_styles.append(("FONTNAME",  (j, i), (j, i), "Helvetica-Bold"))
            elif v_lower == "negatif":
                sampel_row_styles.append(("TEXTCOLOR", (j, i), (j, i), MERAH))
                sampel_row_styles.append(("FONTNAME",  (j, i), (j, i), "Helvetica-Bold"))

    t_sampel.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), BIRU),
        ("TEXTCOLOR",    (0, 0), (-1, 0), colors.white),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [ABU_MUDA, colors.white]),
        ("ALIGN",        (0, 0), (-1, -1), "LEFT"),
        ("VALIGN",       (0, 0), (-1, -1), "TOP"),
        ("GRID",         (0, 0), (-1, -1), 0.3, BORDER),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LEFTPADDING",  (0, 0), (-1, -1), 6),
        ("WORDWRAP",     (0, 0), (-1, -1), True),
    ] + sampel_row_styles))
    story.append(t_sampel)

    # ── FOOTER ───────────────────────────────────────────────────────────────
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceAfter=6))
    story.append(Paragraph(
        f"{judul_skripsi} &nbsp;·&nbsp; Metode: Lexicon-Based &amp; Naive Bayes Multinomial "
        f"&nbsp;·&nbsp; Skripsi 2025 &nbsp;·&nbsp; Dicetak {tgl}",
        styles["footer"],
    ))

    doc.build(story)
    return buffer.getvalue()
