"""
app.py
------
SmartStock & Promo-AI: Asisten Operasional & Analitik Bisnis Nyata UMKM (1 Outlet)
Fitur terintegrasi penuh:
  1. Dashboard Analitik AI (ABC-XYZ, FP-Growth Bundling, Holt-Winters & Safety Stock)
  2. Kasir POS Nyata (Menu & harga otomatis dari katalog, stok bahan baku otomatis terpotong)
  3. Kelola Stok Bahan Baku & Resep Menu (Input gram/kg/ml/liter/pcs, tanggal expired/FEFO,
     pembuatan menu baru + takaran resep BOM)
  4. Rekomendasi Paket Bundling Promosi Anti-Rugi (Menggabungkan produk kurang laku + Best Seller
     dengan margin aman terjaga)
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import (
    DEFAULT_SINGLE_OUTLET_DATASET,
    UNIT_CONVERSIONS,
    add_ingredient_stock_batch,
    bulk_insert_dataframe,
    clear_transactions,
    delete_batch_by_id,
    delete_transaction_by_id,
    format_stock_qty,
    get_data_signature,
    get_ingredient_batches,
    get_ingredients_summary,
    get_menus_with_recipes,
    get_recipe_details_for_menu,
    get_transactions,
    init_db,
    insert_receipt_items,
    to_base_unit,
    upsert_menu_and_recipe,
)
from prep_model import (
    DEFAULT_COGS_MAP,
    DEFAULT_FALLBACK_COGS,
    _forecast_single_scope,
    compute_abc_xyz,
    run_pipeline,
)

# ==============================================================================
# KONFIGURASI HALAMAN & PALET WARNA EXECUTIVE DARK-MODE
# ==============================================================================
st.set_page_config(
    page_title="SmartStock & Promo-AI | Sistem Operasional & AI UMKM",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    # Bright, clean palette inspired by the supplied dashboard reference.
    "bg": "#F3F8F8",
    "card_bg": "#FFFFFF",
    "border": "#E3ECEC",
    "emerald": "#159B8B",
    "emerald_soft": "#E5F6F2",
    "amber": "#E9A23B",
    "amber_soft": "#FFF4DF",
    "coral": "#E36F78",
    "coral_soft": "#FCEBED",
    "sky": "#5B91D6",
    "text": "#1D3440",
    "muted": "#71858D",
}

SEGMENT_COLOR_MAP = {
    "Produk Bintang (AX)": COLORS["emerald"],
    "Stabil (BX/CX)": COLORS["sky"],
    "Fluktuatif (AY/BY/CY/AZ)": COLORS["amber"],
    "Stok Mengendap (BZ/CZ)": COLORS["coral"],
}

SEGMENT_GROUP_ID_MAP = {
    "Produk Bintang (AX)": "Produk Bintang (AX)",
    "Stabil (BX/CX)": "Stabil (BX/CX)",
    "Fluktuatif (AY/BY/CY/AZ)": "Fluktuatif (AY/BY/CY/AZ)",
    "Dead Stock (BZ/CZ)": "Stok Mengendap (BZ/CZ)",
}

DEFAULT_POS_CATEGORIES = [
    "Kopi Seduh",
    "Teh & Non-Kopi",
    "Roti & Kue",
    "Cokelat Seduh",
    "Makanan Berat",
    "Snack",
    "Biji Kopi & Retail",
    "Lainnya",
]


def format_id_number(value: float, decimals: int = 0) -> str:
    if decimals > 0:
        formatted = f"{value:,.{decimals}f}"
    else:
        formatted = f"{value:,.0f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def format_rupiah(value: float, compact: bool = False) -> str:
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if compact:
        if abs_val >= 1_000_000_000:
            return f"{sign}Rp {format_id_number(abs_val / 1_000_000_000, 2)} M"
        if abs_val >= 1_000_000:
            return f"{sign}Rp {format_id_number(abs_val / 1_000_000, 1)} Jt"
    return f"{sign}Rp {format_id_number(abs_val, 0)}"


def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(135deg, #F3F8F8 0%, #F7FAFC 58%, #EEF6F5 100%);
            color: {COLORS["text"]};
        }}
        .block-container {{
            padding-top: 1.3rem;
            padding-bottom: 2.2rem;
            max-width: 1440px;
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D5960 0%, #0A4B53 100%);
            border-right: 1px solid #0B5960;
        }}
        section[data-testid="stSidebar"] * {{ color: #F2FBFA; }}
        section[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
            background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.20);
        }}
        section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
            background: #19B99B; border: 0; color: #FFFFFF;
        }}
        .exec-header {{
            background: linear-gradient(120deg, #FFFFFF 0%, #F0FAF8 100%);
            border: 1px solid {COLORS["border"]};
            border-radius: 18px;
            padding: 20px 24px;
            margin-bottom: 18px;
            box-shadow: 0 8px 24px rgba(31, 74, 78, .06);
        }}
        .exec-title {{
            font-size: 1.72rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: {COLORS["text"]};
        }}
        .exec-subtitle {{
            font-size: 0.92rem;
            color: {COLORS["muted"]};
            margin-top: 5px;
            margin-bottom: 0;
        }}
        .exec-badge {{
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            background-color: {COLORS["emerald_soft"]};
            color: {COLORS["emerald"]};
            border: 1px solid rgba(16, 185, 129, 0.35);
            margin-right: 8px;
        }}
        .kpi-card {{
            background-color: {COLORS["card_bg"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 12px;
            padding: 15px 18px;
            min-height: 135px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {COLORS["muted"]};
            font-weight: 700;
            margin-bottom: 5px;
        }}
        .kpi-value {{
            font-size: 1.58rem;
            font-weight: 800;
            color: {COLORS["text"]};
            line-height: 1.15;
            margin-bottom: 4px;
        }}
        .kpi-sub {{
            font-size: 0.77rem;
            color: {COLORS["muted"]};
            margin-bottom: 5px;
        }}
        .kpi-delta-pos {{
            color: {COLORS["emerald"]};
            font-size: 0.80rem;
            font-weight: 600;
        }}
        .kpi-delta-warn {{
            color: {COLORS["amber"]};
            font-size: 0.80rem;
            font-weight: 600;
        }}
        .kpi-delta-neg {{
            color: {COLORS["coral"]};
            font-size: 0.80rem;
            font-weight: 600;
        }}
        .mape-badge {{
            display: inline-block;
            background-color: rgba(59, 130, 246, 0.16);
            color: #60A5FA;
            border: 1px solid rgba(59, 130, 246, 0.35);
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 700;
            margin-left: 6px;
        }}
        .section-title {{
            font-size: 1.10rem;
            font-weight: 700;
            color: {COLORS["text"]};
            margin-top: 8px;
            margin-bottom: 10px;
            padding-left: 12px;
            border-left: 4px solid {COLORS["emerald"]};
        }}
        .bundle-promo-card {{
            background: linear-gradient(145deg, #FFFFFF 0%, #F4FBF9 100%);
            border: 1px solid {COLORS["border"]};
            border-top: 4px solid {COLORS["emerald"]};
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
        }}
        /* Modern navigation and dashboard polish */
        div[role="radiogroup"] {{
            background: #FFFFFF;
            border: 1px solid {COLORS["border"]};
            border-radius: 16px;
            padding: 8px;
            gap: 8px;
            box-shadow: 0 5px 18px rgba(31, 74, 78, .05);
        }}
        div[role="radiogroup"] label {{
            background: #F4F8F8;
            border: 1px solid transparent;
            border-radius: 11px;
            padding: 9px 13px;
            font-weight: 650;
            transition: all .15s ease;
        }}
        div[role="radiogroup"] label:has(input:checked) {{
            background: #E4F6F1;
            border-color: #A8DED2;
            color: #087D70;
        }}
        .dash-section {{
            background: #FFFFFF;
            border: 1px solid {COLORS["border"]};
            border-radius: 17px;
            padding: 17px 18px 10px 18px;
            margin: 12px 0 16px 0;
            box-shadow: 0 7px 22px rgba(31, 74, 78, .045);
        }}
        .dash-section-title {{ font-size: 1.04rem; font-weight: 800; color: {COLORS["text"]}; margin-bottom: 2px; }}
        .dash-section-sub {{ color: {COLORS["muted"]}; font-size: .79rem; margin-bottom: 10px; }}
        .metric-card {{ background: #FFFFFF; border: 1px solid {COLORS["border"]}; border-radius: 14px; padding: 14px 15px; min-height: 105px; box-shadow: 0 5px 16px rgba(31,74,78,.035); }}
        .metric-name {{ color: {COLORS["muted"]}; font-size: .73rem; font-weight: 750; text-transform: uppercase; letter-spacing: .035em; }}
        .metric-number {{ color: {COLORS["text"]}; font-size: 1.36rem; font-weight: 850; margin-top: 5px; }}
        .metric-note {{ color: {COLORS["muted"]}; font-size: .73rem; margin-top: 2px; }}
        .nav-caption {{ color: #BFE7DF; font-size: .69rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; margin: 6px 0 8px 2px; }}
        .stPlotlyChart {{ border-radius: 12px; }}
        .bundle-tag {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            margin-right: 6px;
        }}
        .tag-slow {{
            background-color: {COLORS["coral_soft"]};
            color: #B94D58;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }}
        .tag-best {{
            background-color: {COLORS["emerald_soft"]};
            color: #087D70;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }}
        .alert-card {{
            border-radius: 10px;
            padding: 13px 16px;
            margin-top: 10px;
            border: 1px solid;
            font-size: 0.89rem;
            line-height: 1.5;
        }}
        .alert-red {{
            background-color: {COLORS["coral_soft"]};
            border-color: rgba(239, 68, 68, 0.45);
            color: #A63F4B;
        }}
        .alert-amber {{
            background-color: {COLORS["amber_soft"]};
            border-color: rgba(245, 158, 11, 0.45);
            color: #94620B;
        }}
        .alert-green {{
            background-color: {COLORS["emerald_soft"]};
            border-color: rgba(16, 185, 129, 0.45);
            color: #087D70;
        }}
        .insight-card {{
            background-color: {COLORS["card_bg"]};
            border: 1px solid {COLORS["border"]};
            border-top: 3px solid {COLORS["emerald"]};
            border-radius: 12px;
            padding: 16px 18px;
            min-height: 190px;
        }}
        .insight-card-amber {{ border-top-color: {COLORS["amber"]}; }}
        .insight-card-red {{ border-top-color: {COLORS["coral"]}; }}
        .insight-head {{
            font-size: 0.96rem;
            font-weight: 700;
            color: {COLORS["text"]};
            margin-bottom: 8px;
        }}
        .insight-body {{
            font-size: 0.86rem;
            color: #526872;
            line-height: 1.55;
        }}
        /* Global light-dashboard polish */
        .block-container {{ padding-top: 1.15rem; max-width: 1500px; }}
        h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {{ color: #1D3440; }}
        div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stExpander"],
        div[data-testid="stForm"], div[data-testid="stDataFrame"] {{
            border-color: #E3ECEC !important; border-radius: 14px !important;
        }}
        div[data-testid="stMetric"] {{
            background: #FFFFFF; border: 1px solid #E3ECEC; border-radius: 15px;
            padding: 15px 17px; box-shadow: 0 5px 18px rgba(31,74,78,.045);
        }}
        div[data-testid="stMetricLabel"] p {{ color: #71858D !important; font-weight: 600; }}
        div[data-testid="stMetricValue"] {{ color: #1D3440 !important; }}
        div[data-testid="stTabs"] button[role="tab"] {{
            background: #FFFFFF; border: 1px solid #E3ECEC; border-radius: 10px 10px 0 0;
            padding: 10px 15px; margin-right: 5px; color: #526872;
        }}
        div[data-testid="stTabs"] button[aria-selected="true"] {{
            background: #E5F6F2; color: #087D70 !important; border-bottom: 3px solid #159B8B;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px; font-weight: 650; transition: all .15s ease;
        }}
        .stButton > button[kind="primary"] {{
            background: #159B8B; border-color: #159B8B; color: #FFFFFF;
        }}
        input, textarea, div[data-baseweb="select"] > div {{
            background: #FFFFFF !important; border-color: #DCE7E8 !important; border-radius: 9px !important;
        }}
        div[data-testid="stAlert"] {{ border-radius: 12px; }}
        [data-testid="stDataFrame"] {{ background: #FFFFFF; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# CACHING PEMROSESAN AI
# ==============================================================================
@st.cache_data(show_spinner="Menjalankan 3 Mesin AI pada data outlet...")
def compute_ai_bundle(data_signature: str) -> dict[str, Any]:
    _ = data_signature
    tx_df = get_transactions()
    if tx_df.empty:
        return {"empty": True}

    bundle = run_pipeline(tx_df, output_dir=None, save_outputs=False)
    bundle["empty"] = False
    bundle["raw_tx"] = tx_df
    return bundle


@st.cache_data(show_spinner=False)
def compute_filtered_forecast(
    daily_sales_df: pd.DataFrame,
    scope_label: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if daily_sales_df.empty:
        return pd.DataFrame(), {}
    min_d = daily_sales_df["transaction_date"].min()
    max_d = daily_sales_df["transaction_date"].max()
    full_idx = pd.date_range(min_d, max_d, freq="D")
    daily_agg = (
        daily_sales_df.groupby("transaction_date", as_index=True)
        .agg(sales=("total_sales", "sum"), qty=("total_qty", "sum"))
        .reindex(full_idx, fill_value=0.0)
        .fillna(0.0)
    )
    return _forecast_single_scope(daily_agg, scope_label)


def load_single_outlet_demo_to_db() -> int:
    """Memuat dataset demo satu kali ke database yang masih kosong."""
    existing = get_transactions()
    if not existing.empty:
        raise RuntimeError(
            "Database sudah berisi transaksi. Kosongkan database terlebih dahulu "
            "melalui fitur pengelolaan data jika memang ingin memuat ulang dataset demo; "
            "langkah ini mencegah transaksi terduplikasi."
        )
    if not DEFAULT_SINGLE_OUTLET_DATASET.exists():
        raise FileNotFoundError(
            f"File dataset 1 outlet '{DEFAULT_SINGLE_OUTLET_DATASET}' tidak ditemukan."
        )
    suffix = DEFAULT_SINGLE_OUTLET_DATASET.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df_1out = pd.read_excel(DEFAULT_SINGLE_OUTLET_DATASET)
    elif suffix == ".csv":
        df_1out = pd.read_csv(DEFAULT_SINGLE_OUTLET_DATASET)
    else:
        raise ValueError("Dataset demo harus berformat .xlsx, .xls, atau .csv")
    return bulk_insert_dataframe(df_1out, price_multiplier=1.0)


def build_csv_template_bytes() -> bytes:
    template_df = pd.DataFrame(
        [
            {
                "transaction_date": "2026-12-16",
                "transaction_time": "09:15:00",
                "transaction_qty": 2,
                "store_location": "Kopi Senja - Sleman",
                "unit_price": 22000,
                "product_category": "Kopi Seduh",
                "product_detail": "Kopi Susu Gula Aren",
            },
            {
                "transaction_date": "2026-12-16",
                "transaction_time": "09:15:00",
                "transaction_qty": 1,
                "store_location": "Kopi Senja - Sleman",
                "unit_price": 24000,
                "product_category": "Roti & Kue",
                "product_detail": "Butter Croissant",
            },
        ]
    )
    return template_df.to_csv(index=False).encode("utf-8")


# ==============================================================================
# BUILDERS VISUALISASI PLOTLY
# ==============================================================================
def build_forecast_chart(
    fc_df: pd.DataFrame,
    metrics: dict[str, Any],
    outlet_label: str,
) -> go.Figure:
    fig = go.Figure()
    hist = fc_df[fc_df["type"] == "actual"].sort_values("date").copy()
    pred = fc_df[fc_df["type"] == "forecast"].sort_values("date").copy()

    if not hist.empty and not pred.empty:
        bridge_dates = pd.concat([hist["date"].tail(1), pred["date"]])
        bridge_sales = pd.concat([hist["sales"].tail(1), pred["sales"]])
    else:
        bridge_dates = pred["date"]
        bridge_sales = pred["sales"]

    if not pred.empty:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([pred["date"], pred["date"][::-1]]),
                y=pd.concat([pred["yhat_upper"], pred["yhat_lower"][::-1]]),
                fill="toself",
                fillcolor="rgba(245, 158, 11, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Rentang estimasi (heuristik, bukan interval 95% terkalibrasi)",
            )
        )

    if not hist.empty:
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["sales"],
                mode="lines+markers" if len(hist) <= 15 else "lines",
                name="Omzet Aktual (Historis)",
                line=dict(color=COLORS["emerald"], width=2.4),
                customdata=[format_rupiah(v) for v in hist["sales"]],
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Aktual: <b>%{customdata}</b><extra></extra>",
            )
        )

    if not pred.empty:
        fig.add_trace(
            go.Scatter(
                x=bridge_dates,
                y=bridge_sales,
                mode="lines+markers",
                name="Proyeksi 14 Hari (Holt-Winters)",
                line=dict(color=COLORS["amber"], width=2.8, dash="dash"),
                marker=dict(size=6, color=COLORS["amber"]),
                customdata=[format_rupiah(v) for v in bridge_sales],
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Proyeksi: <b>%{customdata}</b><extra></extra>",
            )
        )

    ss_sales = float(metrics.get("safety_stock_sales", 0.0))
    ss_qty = float(metrics.get("safety_stock_qty", 0.0))
    if ss_sales > 0:
        fig.add_hline(
            y=ss_sales,
            line_dash="dot",
            line_color=COLORS["coral"],
            line_width=2.0,
            annotation_text=(
                f"Batas Stok Pengaman: {format_rupiah(ss_sales)}/hari "
                f"({format_id_number(ss_qty)} unit)"
            ),
            annotation_position="bottom left",
            annotation_font_color="#B94D58",
            annotation_font_size=12,
        )

    fig.update_layout(
        title=dict(
            text=f"Kurva Proyeksi Omzet 14 Hari & Batas Stok Pengaman — {outlet_label}",
            font=dict(size=15, color=COLORS["text"]),
            x=0.0,
            y=0.96,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.72)",
        font=dict(color=COLORS["text"], size=12),
        height=350,
        margin=dict(l=16, r=20, t=72, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="rgba(29,52,64,0.10)", title="Tanggal Transaksi"),
        yaxis=dict(
            gridcolor="rgba(29,52,64,0.10)",
            title="Omzet Harian (Rp)",
            rangemode="tozero",
            tickprefix="Rp ",
            separatethousands=True,
        ),
        hovermode="x unified",
    )
    return fig


def build_abc_xyz_scatter(abc_df: pd.DataFrame) -> go.Figure:
    plot_df = abc_df.copy()
    plot_df["segment_label_id"] = plot_df["segment_group"].map(
        lambda s: SEGMENT_GROUP_ID_MAP.get(s, s)
    )
    plot_df["bubble_size"] = np.clip(plot_df["net_profit"], 1.0, None)
    plot_df["avg_price_txt"] = [format_rupiah(v) for v in plot_df["avg_unit_price"]]
    plot_df["unit_margin_txt"] = [format_rupiah(v) for v in plot_df["unit_net_margin"]]
    plot_df["profit_txt"] = [format_rupiah(v) for v in plot_df["net_profit"]]

    fig = px.scatter(
        plot_df,
        x="total_qty",
        y="unit_net_margin",
        size="bubble_size",
        color="segment_label_id",
        color_discrete_map=SEGMENT_COLOR_MAP,
        size_max=38,
        custom_data=[
            "product_detail",
            "product_category",
            "segment",
            "avg_price_txt",
            "unit_margin_txt",
            "profit_txt",
            "cv",
            "margin_pct",
        ],
        title="Matriks Kuadran Produk ABC-XYZ (Volume vs Laba/Unit)",
    )
    fig.update_traces(
        marker=dict(line=dict(width=1, color="rgba(255,255,255,0.28)"), opacity=0.88),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Kategori: %{customdata[1]} | Kelas: <b>%{customdata[2]}</b><br>"
            "Terjual: %{x:,.0f} unit<br>"
            "Harga Rata-rata: %{customdata[3]}<br>"
            "Laba/Unit: <b>%{customdata[4]}</b> (%{customdata[7]:.1f}%)<br>"
            "Total Laba Bersih: <b>%{customdata[5]}</b><br>"
            "Variasi Permintaan (CV): %{customdata[6]:.2f}<extra></extra>"
        ),
    )
    if len(plot_df) >= 2:
        fig.add_vline(
            x=float(plot_df["total_qty"].median()),
            line_dash="dot",
            line_color="rgba(113,133,141,0.38)",
            line_width=1.2,
        )
        fig.add_hline(
            y=float(plot_df["unit_net_margin"].median()),
            line_dash="dot",
            line_color="rgba(113,133,141,0.38)",
            line_width=1.2,
        )
    fig.update_layout(
        title=dict(font=dict(size=14, color=COLORS["text"]), x=0.0, y=0.96),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.72)",
        font=dict(color=COLORS["text"], size=11),
        height=410,
        margin=dict(l=16, r=16, t=88, b=46),
        legend=dict(
            title="",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10),
        ),
        xaxis=dict(gridcolor="rgba(29,52,64,0.10)", title="Volume Terjual (Unit)"),
        yaxis=dict(
            gridcolor="rgba(29,52,64,0.10)",
            title="Laba Bersih per Unit (Rp)",
            tickprefix="Rp ",
            separatethousands=True,
        ),
    )
    return fig


def build_top_bundling_chart(rules_df: pd.DataFrame) -> go.Figure:
    if rules_df.empty:
        fig = go.Figure()
        fig.update_layout(
            title=dict(
                text="Top Pasangan Menu Terbeli Bersama (Rasio Lift)",
                font=dict(size=14, color=COLORS["text"]),
                x=0.0,
                y=0.96,
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.72)",
            height=410,
            annotations=[
                dict(
                    text="Belum cukup transaksi multi-item untuk pola asosiasi.",
                    showarrow=False,
                    font=dict(color=COLORS["muted"], size=13),
                )
            ],
        )
        return fig

    dedup = rules_df.copy()
    dedup["pair_key"] = dedup.apply(
        lambda r: " + ".join(sorted([str(r["antecedents"]), str(r["consequents"])])),
        axis=1,
    )
    dedup = (
        dedup.sort_values(["lift", "confidence"], ascending=[False, False])
        .drop_duplicates(subset=["pair_key"])
        .head(10)
        .sort_values("lift", ascending=True)
    )
    dedup["pair_label"] = dedup["antecedents"] + " + " + dedup["consequents"]
    dedup["confidence_pct"] = dedup["confidence"] * 100.0
    dedup["support_pct"] = dedup["support"] * 100.0

    fig = go.Figure(
        go.Bar(
            x=dedup["lift"],
            y=dedup["pair_label"],
            orientation="h",
            marker=dict(
                color=dedup["lift"],
                colorscale=[[0, "#059669"], [0.5, "#10B981"], [1, "#34D399"]],
            ),
            text=[f"{format_id_number(v, 2)}x" for v in dedup["lift"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([dedup["confidence_pct"], dedup["support_pct"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Rasio Lift: <b>%{x:.2f}x</b><br>"
                "Peluang Terbeli Bersama: <b>%{customdata[0]:.1f}%</b><extra></extra>"
            ),
        )
    )
    max_lift = float(dedup["lift"].max()) if not dedup.empty else 2.0
    fig.update_layout(
        title=dict(
            text="Top Pasangan Menu Terbeli Bersama (Rasio Lift)",
            font=dict(size=14, color=COLORS["text"]),
            x=0.0,
            y=0.96,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.72)",
        font=dict(color=COLORS["text"], size=11),
        height=410,
        margin=dict(l=10, r=55, t=64, b=46),
        xaxis=dict(
            gridcolor="rgba(29,52,64,0.10)",
            title="Rasio Lift (x kali lipat peluang beli bersama)",
            range=[0, max_lift * 1.24],
        ),
        yaxis=dict(gridcolor="rgba(255,255,255,0.04)", title="", automargin=True),
    )
    return fig


# ==============================================================================
# TAB 1: DASHBOARD ANALITIK AI (1 OUTLET)
# ==============================================================================
def render_dashboard_tab(
    dataset_bundle: dict[str, Any],
    outlet_name: str,
    selected_categories: list[str],
    all_categories: list[str],
    global_cogs_offset: float,
) -> None:
    if dataset_bundle.get("empty", True):
        st.info(
            "📭 Belum ada data transaksi penjualan. Silakan **catat transaksi di tab Kasir (POS)** "
            "atau klik tombol **Muat Dataset 1 Outlet (Kopi Senja - Sleman)** di menu kiri."
        )
        return

    meta = dataset_bundle["metadata"]
    pds = dataset_bundle["product_daily_store"].copy()
    hourly_df = dataset_bundle["hourly_pattern"].copy()
    bundling_rules_all = dataset_bundle["bundling_rules"].copy()

    pds = pds[pds["product_category"].isin(selected_categories)].copy()
    hourly_df = hourly_df[hourly_df["product_category"].isin(selected_categories)].copy()
    if pds.empty:
        st.warning("Tidak ada data pada kategori terpilih.")
        return

    # Integrasi HPP aktual dari resep bahan baku jika tersedia
    menus_df = get_menus_with_recipes()
    menu_hpp_ratio_map: dict[str, float] = {}
    if not menus_df.empty:
        for _, m in menus_df.iterrows():
            if float(m["selling_price"]) > 0 and float(m["hpp_resep"]) > 0:
                menu_hpp_ratio_map[str(m["menu_name"]).lower()] = (
                    float(m["hpp_resep"]) / float(m["selling_price"])
                )

    def _resolve_cogs_ratio(row: pd.Series) -> float:
        m_key = str(row["product_detail"]).lower()
        base_r = menu_hpp_ratio_map.get(m_key, float(row["cogs_ratio"]))
        return float(np.clip(base_r + (global_cogs_offset / 100.0), 0.05, 0.95))

    pds["cogs_ratio_active"] = pds.apply(_resolve_cogs_ratio, axis=1)
    pds["estimated_cogs"] = pds["total_sales"] * pds["cogs_ratio_active"]
    pds["net_profit"] = pds["total_sales"] - pds["estimated_cogs"]

    abc_df = compute_abc_xyz(
        pds,
        date_min=pd.to_datetime(meta["date_min"]),
        date_max=pd.to_datetime(meta["date_max"]),
    )

    is_all_cat = set(selected_categories) == set(all_categories)
    if is_all_cat:
        fc_df = dataset_bundle["forecast_results"][
            dataset_bundle["forecast_results"]["store_location"] == "All Locations"
        ].copy()
        fc_metrics = dataset_bundle["model_metrics"]["All Locations"]
    else:
        fc_df, fc_metrics = compute_filtered_forecast(
            pds[["transaction_date", "total_sales", "total_qty"]],
            scope_label=f"{outlet_name} (Kategori Terpilih)",
        )

    # KPI Row
    total_sales_idr = float(pds["total_sales"].sum())
    total_profit_idr = float(pds["net_profit"].sum())
    net_margin_pct = (total_profit_idr / total_sales_idr * 100.0) if total_sales_idr > 0 else 0.0

    dead_stock_df = abc_df[abc_df["is_dead_stock"]]
    dead_stock_count = int(len(dead_stock_df))
    total_sku_count = max(int(len(abc_df)), 1)

    # Cek bahan baku kritis (stok menipis atau mendekati expired <= 7 hari)
    ing_sum = get_ingredients_summary()
    batches_df = get_ingredient_batches()
    today_str = datetime.now().strftime("%Y-%m-%d")
    soon_str = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
    low_ing_cnt = int((ing_sum["total_stock_base"] <= ing_sum["min_stock_base"]).sum()) if not ing_sum.empty else 0
    exp_soon_cnt = int(
        ((batches_df["qty_remaining_base"] > 0) & (batches_df["expired_date"] <= soon_str)).sum()
    ) if not batches_df.empty else 0

    fc_14d_sales_idr = float(fc_metrics.get("forecast_14d_total_sales", 0.0))
    fc_delta_pct = float(fc_metrics.get("forecast_delta_pct", 0.0))
    mape_raw = fc_metrics.get("mape_pct")
    mape_val = float(mape_raw) if mape_raw is not None else float("nan")

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Total Omzet ({outlet_name})</div>
                    <div class="kpi-value">{format_rupiah(total_sales_idr, compact=True)}</div>
                    <div class="kpi-sub">{format_rupiah(total_sales_idr)}</div>
                </div>
                <div class="kpi-delta-pos">● Dari {format_id_number(pds['total_qty'].sum())} porsi terjual</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Estimasi Laba Bersih (HPP Resep)</div>
                    <div class="kpi-value">{format_rupiah(total_profit_idr, compact=True)}</div>
                    <div class="kpi-sub">{format_rupiah(total_profit_idr)}</div>
                </div>
                <div class="kpi-delta-pos">● Margin Bersih: {format_id_number(net_margin_pct, 1)}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        alert_cls = "kpi-delta-neg" if (low_ing_cnt > 0 or exp_soon_cnt > 0) else "kpi-delta-pos"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Status Bahan Baku & Expired</div>
                    <div class="kpi-value">{low_ing_cnt} Menipis • {exp_soon_cnt} Exp ≤7h</div>
                    <div class="kpi-sub">{dead_stock_count}/{total_sku_count} menu masuk kategori kurang laku</div>
                </div>
                <div class="{alert_cls}">{'⚠ Segera cek tab Kelola Stok!' if (low_ing_cnt + exp_soon_cnt) > 0 else '✅ Seluruh stok bahan baku aman'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        fc_cls = "kpi-delta-pos" if fc_delta_pct >= 0 else "kpi-delta-warn"
        mape_badge = (
            f"MAPE: {format_id_number(mape_val, 1)}%"
            if fc_metrics.get("evaluation_status") == "evaluated_holdout" and np.isfinite(mape_val)
            else "Evaluasi belum cukup"
        )
        st.markdown(
            f"""
            <div class="kpi-card">
                <div>
                    <div class="kpi-label">Proyeksi Omzet 14 Hari <span class="mape-badge">{mape_badge}</span></div>
                    <div class="kpi-value">{format_rupiah(fc_14d_sales_idr, compact=True)}</div>
                    <div class="kpi-sub">{format_rupiah(fc_14d_sales_idr)}</div>
                </div>
                <div class="{fc_cls}">{'▲' if fc_delta_pct >= 0 else '▼'} {fc_delta_pct:+.1f}% vs periode terakhir</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.plotly_chart(build_forecast_chart(fc_df, fc_metrics, outlet_name), width="stretch")
        with st.expander("Detail evaluasi model dan batasan metodologi"):
            if fc_metrics.get("evaluation_status") == "evaluated_holdout":
                st.write({
                    "MAE": fc_metrics.get("mae"),
                    "RMSE": fc_metrics.get("rmse"),
                    "WAPE (%)": fc_metrics.get("wape_pct"),
                    "sMAPE (%)": fc_metrics.get("smape_pct"),
                    "MAPE (%) pada aktual > 0": fc_metrics.get("mape_pct"),
                    "MAE baseline naif": fc_metrics.get("naive_mae"),
                    "Model mengungguli baseline": fc_metrics.get("model_beats_naive_mae"),
                })
            else:
                st.warning("Riwayat belum cukup untuk evaluasi holdout. Jangan menampilkan metrik sebagai 0% error.")
            st.caption("Evaluasi memakai pemisahan waktu (data masa lalu untuk pelatihan, periode setelahnya untuk pengujian). Hasil hanya berlaku untuk dataset dan periode ini.")
            st.caption("Rentang pada grafik merupakan estimasi heuristik dari residual, bukan interval prediksi 95% yang telah dikalibrasi.")

    # Ringkasan evaluasi model ditampilkan langsung, bukan disembunyikan di expander.
    st.markdown('<div class="section-title">Evaluasi Model Forecasting</div>', unsafe_allow_html=True)
    eval_ok = fc_metrics.get("evaluation_status") == "evaluated_holdout"
    metric_specs = [
        ("MAE", fc_metrics.get("mae"), "Rata-rata error absolut (Rp)"),
        ("RMSE", fc_metrics.get("rmse"), "Error besar mendapat penalti lebih tinggi (Rp)"),
        ("WAPE", fc_metrics.get("wape_pct"), "Error berbobot volume (%)"),
        ("sMAPE", fc_metrics.get("smape_pct"), "Error persentase simetris (%)"),
        ("MAPE", fc_metrics.get("mape_pct"), "Hanya aktual bernilai > 0 (%)"),
    ]
    if eval_ok:
        eval_cols = st.columns(5, gap="small")
        for col, (label, value, note) in zip(eval_cols, metric_specs):
            with col:
                val_text = "—" if value is None or not np.isfinite(float(value)) else (f"{format_id_number(float(value), 2)}%" if label in {"WAPE", "sMAPE", "MAPE"} else format_rupiah(float(value), compact=True))
                st.markdown(f'<div class="metric-card"><div class="metric-name">{label}</div><div class="metric-number">{val_text}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
        baseline_mae = fc_metrics.get("naive_mae")
        beats = fc_metrics.get("model_beats_naive_mae")
        if baseline_mae is not None and np.isfinite(float(baseline_mae)):
            verdict = "Model lebih baik daripada baseline naif" if beats else "Model belum mengungguli baseline naif"
            verdict_color = COLORS["emerald"] if beats else COLORS["coral"]
            st.markdown(f'<div style="margin:10px 0 4px;padding:11px 14px;border-radius:11px;background:{COLORS["emerald_soft"] if beats else COLORS["coral_soft"]};color:{verdict_color};font-weight:750;">{verdict} · MAE baseline: {format_rupiah(float(baseline_mae), compact=True)}</div>', unsafe_allow_html=True)
        st.caption(f"Evaluasi holdout kronologis: {fc_metrics.get('test_split_days', '—')} hari pengujian dari {fc_metrics.get('history_days', '—')} hari historis. Metrik bukan jaminan performa di periode lain.")
    else:
        st.warning("Evaluasi holdout belum tersedia atau riwayat belum cukup. Metrik tidak ditampilkan sebagai nol.")

    c_v1, c_v2 = st.columns([1.05, 1.0], gap="large")
    with c_v1:
        with st.container(border=True):
            st.plotly_chart(build_abc_xyz_scatter(abc_df), width="stretch")
    with c_v2:
        with st.container(border=True):
            st.plotly_chart(build_top_bundling_chart(bundling_rules_all), width="stretch")

    # Grafik pendukung untuk membaca pola penjualan, produk, kategori, dan jam ramai.
    st.markdown('<div class="section-title">Eksplorasi Pola Penjualan</div>', unsafe_allow_html=True)
    chart_a, chart_b = st.columns(2, gap="large")
    with chart_a:
        with st.container(border=True):
            daily_sales = pds.copy()
            daily_sales["transaction_date"] = pd.to_datetime(daily_sales["transaction_date"])
            daily_sales = daily_sales.groupby("transaction_date", as_index=False).agg(total_sales=("total_sales", "sum"), total_qty=("total_qty", "sum")).sort_values("transaction_date")
            fig_daily = px.area(daily_sales, x="transaction_date", y="total_sales", markers=True, title="Tren Omzet Harian", labels={"transaction_date":"Tanggal", "total_sales":"Omzet (Rp)"})
            fig_daily.update_traces(line_color=COLORS["emerald"], fillcolor="rgba(21,155,139,.15)", hovertemplate="%{x|%d %b %Y}<br>Omzet: Rp%{y:,.0f}<extra></extra>")
            fig_daily.update_layout(height=330, margin=dict(l=12,r=12,t=55,b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", font_color=COLORS["text"], xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#EDF2F2", tickprefix="Rp ", separatethousands=True))
            st.plotly_chart(fig_daily, width="stretch")
    with chart_b:
        with st.container(border=True):
            cat_sales = pds.groupby("product_category", as_index=False)["total_sales"].sum().sort_values("total_sales", ascending=True)
            fig_cat = px.bar(cat_sales, x="total_sales", y="product_category", orientation="h", title="Kontribusi Omzet per Kategori", labels={"total_sales":"Omzet (Rp)", "product_category":"Kategori"}, text_auto=".2s", color="total_sales", color_continuous_scale=["#BDE9DF", COLORS["emerald"]])
            fig_cat.update_layout(height=330, margin=dict(l=12,r=12,t=55,b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", font_color=COLORS["text"], coloraxis_showscale=False, xaxis=dict(gridcolor="#EDF2F2", tickprefix="Rp ", separatethousands=True), yaxis=dict(title=""))
            st.plotly_chart(fig_cat, width="stretch")

    chart_c, chart_d = st.columns(2, gap="large")
    with chart_c:
        with st.container(border=True):
            top_products = pds.groupby("product_detail", as_index=False).agg(total_sales=("total_sales","sum"), total_qty=("total_qty","sum")).nlargest(10,"total_sales").sort_values("total_sales", ascending=True)
            fig_top = px.bar(top_products, x="total_sales", y="product_detail", orientation="h", title="10 Produk dengan Omzet Tertinggi", labels={"total_sales":"Omzet (Rp)","product_detail":"Produk"}, text_auto=".2s", color_discrete_sequence=[COLORS["sky"]])
            fig_top.update_layout(height=360, margin=dict(l=12,r=12,t=55,b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white", font_color=COLORS["text"], xaxis=dict(gridcolor="#EDF2F2", tickprefix="Rp ", separatethousands=True), yaxis=dict(title=""))
            st.plotly_chart(fig_top, width="stretch")
    with chart_d:
        with st.container(border=True):
            if not hourly_df.empty:
                heat = hourly_df.pivot_table(index="Day_Name", columns="Hour", values="total_sales", aggfunc="sum", fill_value=0)
                day_order = [d for d in ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday","Senin","Selasa","Rabu","Kamis","Jumat","Sabtu","Minggu"] if d in heat.index]
                if day_order:
                    heat = heat.reindex(day_order)
                fig_heat = px.imshow(heat, aspect="auto", color_continuous_scale=[[0,"#F0FAF8"],[0.5,"#8DD8C7"],[1,COLORS["emerald"]]], title="Peta Panas Omzet berdasarkan Hari & Jam", labels=dict(x="Jam", y="Hari", color="Omzet (Rp)"))
                fig_heat.update_layout(height=360, margin=dict(l=12,r=12,t=55,b=12), paper_bgcolor="rgba(0,0,0,0)", font_color=COLORS["text"], coloraxis_colorbar=dict(title="Rp", thickness=10))
                st.plotly_chart(fig_heat, width="stretch")
            else:
                st.info("Pola waktu belum tersedia untuk filter kategori ini.")

    # Insight Otomatis
    if not hourly_df.empty:
        day_stats = hourly_df.groupby("Day_Name", as_index=False)["total_sales"].sum().sort_values("total_sales", ascending=False)
        peak_day = str(day_stats.iloc[0]["Day_Name"])
        hour_stats = hourly_df.groupby("Hour", as_index=False)["total_sales"].sum().sort_values("total_sales", ascending=False)
        peak_hour = int(hour_stats.iloc[0]["Hour"])
        peak_win = f"{peak_hour:02d}:00–{min(peak_hour + 2, 23):02d}:00"
    else:
        peak_day, peak_win = "Sabtu", "13:00–15:00"

    ss_qty = float(fc_metrics.get("safety_stock_qty", 0.0))
    ss_sales = float(fc_metrics.get("safety_stock_sales", 0.0))
    class_a_df = abc_df[abc_df["abc_class"] == "A"]
    class_a_share = (
        (class_a_df["total_sales"].sum() / total_sales_idr * 100.0)
        if total_sales_idr > 0
        else 0.0
    )
    slow_names = ", ".join(dead_stock_df["product_detail"].head(3).tolist()) if not dead_stock_df.empty else "Tidak ada"
    best_names = ", ".join(class_a_df["product_detail"].head(3).tolist()) if not class_a_df.empty else "-"

    st.markdown('<div class="section-title">Ringkasan 3 Insight Utama & 2 Rekomendasi Aksi</div>', unsafe_allow_html=True)
    i1, i2, i3 = st.columns(3, gap="medium")
    with i1:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-head">📊 Insight 1: Konsentrasi Omzet & Jam Sibuk</div>
                <div class="insight-body">
                    Sebanyak <b>{len(class_a_df)} produk Kelas A</b> ({best_names}) menyumbang
                    <b>{format_id_number(class_a_share, 1)}%</b> dari total omzet outlet.<br><br>
                    Puncak keramaian transaksi terjadi setiap hari <b>{peak_day}</b> pada pukul <b>{peak_win}</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            f"""
            <div class="insight-card insight-card-amber">
                <div class="insight-head">⚠️ Insight 2 & 3: Risiko Stok & Proyeksi 14 Hari</div>
                <div class="insight-body">
                    • <b>Insight 2 (Stok Mengendap):</b> Terdapat <b>{dead_stock_count} dari {total_sku_count} menu</b>
                    ({slow_names}) berstatus <i>slow-moving / dead stock</i>.<br>
                    • <b>Insight 3 (Tren Permintaan):</b> Model Holt-Winters memproyeksikan omzet 14 hari sebesar
                    <b>{format_rupiah(fc_14d_sales_idr, compact=True)}</b> ({fc_delta_pct:+.1f}%).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i3:
        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-head">🎯 2 Rekomendasi Aksi Operasional</div>
                <div class="insight-body">
                    <b>1. Dynamic Restocking:</b> Siapkan stok bahan baku minimal untuk kapasitas
                    <b>{format_id_number(ss_qty)} porsi/hari</b> (senilai <b>{format_rupiah(ss_sales)}</b>) sebelum pukul {peak_hour:02d}:00.<br><br>
                    <b>2. Bundling Anti-Rugi:</b> Gabungkan item lambat (<i>{slow_names}</i>) dengan Best Seller di tab
                    <b>Rekomendasi Bundling Promosi</b> dengan batas margin aman ≥20%.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# TAB 2: KASIR POS NYATA (MENU & HARGA OTOMATIS + POTONG STOK BAHAN BAKU)
# ==============================================================================
def render_pos_cashier_tab(outlet_name: str, raw_tx: pd.DataFrame) -> None:
    if "pos_cart" not in st.session_state:
        st.session_state["pos_cart"] = []

    menus_df = get_menus_with_recipes()

    st.markdown(
        '<div class="section-title">Aplikasi Kasir (POS) Terintegrasi Resep & Stok Bahan Baku</div>',
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown("#### 🧾 Pilih Menu Pesanan Pelanggan")
            st.caption(
                "Harga menu terisi otomatis dari Katalog Menu. Saat transaksi dibayar/disimpan, "
                "stok bahan baku (kopi, gula aren, susu, pastry, dll.) langsung berkurang sesuai takaran resep."
            )

            c_dt1, c_dt2 = st.columns(2)
            with c_dt1:
                tx_date = st.date_input("Tanggal Transaksi", value=datetime.now().date(), key="pos_dt")
            with c_dt2:
                tx_time = st.time_input(
                    "Jam Transaksi",
                    value=datetime.now().time().replace(second=0, microsecond=0),
                    key="pos_tm",
                )

            if menus_df.empty:
                st.warning("Belum ada menu terdaftar. Tambahkan menu terlebih dahulu di tab Kelola Stok & Menu.")
            else:
                # Filter kategori cepat di kasir
                cat_list = ["Semua Kategori"] + sorted(menus_df["category"].unique().tolist())
                sel_cat_pos = st.selectbox("Filter Kategori Menu", options=cat_list, key="pos_cat_filter")

                filtered_menus = (
                    menus_df
                    if sel_cat_pos == "Semua Kategori"
                    else menus_df[menus_df["category"] == sel_cat_pos]
                ).reset_index(drop=True)

                menu_options = filtered_menus["menu_name"].tolist()
                menu_lookup = filtered_menus.set_index("menu_name").to_dict(orient="index")

                selected_menu_name = st.selectbox(
                    "Pilih Menu Jual",
                    options=menu_options,
                    format_func=lambda m: (
                        f"{m} — {format_rupiah(menu_lookup[m]['selling_price'])} "
                        f"(Sisa kapasitas: {menu_lookup[m]['max_porsi_tersedia']} porsi)"
                    ),
                    key="pos_menu_picker",
                )

                m_info = menu_lookup[selected_menu_name]
                unit_price_auto = float(m_info["selling_price"])
                hpp_auto = float(m_info["hpp_resep"])
                max_porsi = int(m_info["max_porsi_tersedia"])

                c_p1, c_p2, c_p3 = st.columns([1.0, 1.0, 0.9])
                with c_p1:
                    st.text_input(
                        "Harga Satuan Otomatis (Rp)",
                        value=format_rupiah(unit_price_auto),
                        disabled=True,
                        key="pos_auto_price_disp",
                    )
                with c_p2:
                    st.text_input(
                        "Estimasi Modal Bahan (HPP)",
                        value=format_rupiah(hpp_auto),
                        disabled=True,
                        key="pos_auto_hpp_disp",
                    )
                with c_p3:
                    qty_order = st.number_input(
                        "Jumlah Porsi (Qty)",
                        min_value=1,
                        max_value=500,
                        value=1,
                        step=1,
                        key="pos_qty_order",
                    )

                st.caption(f"🧪 **Takaran Bahan per Porsi:** {m_info['komposisi_resep']}")

                qty_in_cart = sum(
                    int(item["transaction_qty"])
                    for item in st.session_state["pos_cart"]
                    if item["product_detail"] == selected_menu_name
                )
                sisa_boleh_pesan = max(0, max_porsi - qty_in_cart)
                is_out_of_stock = sisa_boleh_pesan <= 0 or qty_order > sisa_boleh_pesan

                if max_porsi <= 0:
                    st.error(
                        "⛔ **Stok Habis (0 porsi)!** Salah satu bahan baku untuk menu ini telah habis. "
                        "Silakan isi ulang stok bahan baku di tab **Kelola Stok Bahan Baku & Resep Menu**."
                    )
                elif qty_order > sisa_boleh_pesan:
                    st.warning(
                        f"⚠️ Jumlah pesanan ({qty_order} porsi) melebihi sisa kapasitas bahan baku tersedia "
                        f"({sisa_boleh_pesan} porsi tersisa di luar keranjang)."
                    )

                b1, b2 = st.columns(2)
                with b1:
                    if st.button(
                        "➕ Tambah ke Keranjang Struk",
                        width="stretch",
                        disabled=is_out_of_stock,
                        key="pos_btn_add",
                    ):
                        st.session_state["pos_cart"].append(
                            {
                                "product_detail": selected_menu_name,
                                "product_category": str(m_info["category"]),
                                "product_type": str(m_info["category"]),
                                "transaction_qty": int(qty_order),
                                "unit_price": unit_price_auto,
                                "hpp_unit": hpp_auto,
                            }
                        )
                        st.rerun()

                with b2:
                    disable_pay = is_out_of_stock and len(st.session_state["pos_cart"]) == 0
                    pay_clicked = st.button(
                        "💳 Bayar & Simpan Transaksi",
                        type="primary",
                        width="stretch",
                        disabled=disable_pay,
                        key="pos_btn_pay",
                    )

                # Tampilkan Keranjang Struk Aktif
                cart = st.session_state["pos_cart"]
                if cart:
                    st.divider()
                    st.markdown("**🧺 Keranjang Struk Pelanggan:**")
                    cart_df = pd.DataFrame(cart)
                    cart_df["Subtotal"] = cart_df["transaction_qty"] * cart_df["unit_price"]
                    total_tagihan = float(cart_df["Subtotal"].sum())

                    disp_cart = cart_df[["product_detail", "transaction_qty", "unit_price", "Subtotal"]].copy()
                    disp_cart.columns = ["Menu", "Qty", "Harga (Rp)", "Subtotal (Rp)"]
                    st.dataframe(disp_cart, width="stretch", hide_index=True)

                    c_tot, c_clr = st.columns([1.6, 1.0])
                    c_tot.markdown(f"### Total Bayar: **{format_rupiah(total_tagihan)}**")
                    if c_clr.button("🗑️ Kosongkan Keranjang", width="stretch", key="pos_btn_clear"):
                        st.session_state["pos_cart"] = []
                        st.rerun()

                if pay_clicked:
                    items_to_process = list(st.session_state["pos_cart"])
                    if not items_to_process:
                        items_to_process = [
                            {
                                "product_detail": selected_menu_name,
                                "product_category": str(m_info["category"]),
                                "product_type": str(m_info["category"]),
                                "transaction_qty": int(qty_order),
                                "unit_price": unit_price_auto,
                            }
                        ]

                    saved_n, stock_warns = insert_receipt_items(
                        items=items_to_process,
                        transaction_date=tx_date.strftime("%Y-%m-%d"),
                        transaction_time=tx_time.strftime("%H:%M:%S"),
                        store_location=outlet_name,
                        deduct_stock=True,
                    )
                    st.session_state["pos_cart"] = []
                    st.success(
                        f"✅ Transaksi berhasil disimpan ({saved_n} item) & stok bahan baku otomatis terpotong!"
                    )
                    for w in stock_warns:
                        st.warning(f"⚠️ {w}")
                    st.rerun()

    with col_right:
        with st.container(border=True):
            st.markdown("#### 📥 Impor Rekap Penjualan (CSV / Excel)")
            st.caption(
                "Unggah data historis transaksi (1 outlet) untuk melatih model AI Forecasting & Bundling."
            )
            st.download_button(
                label="📄 Unduh Template CSV 1 Outlet",
                data=build_csv_template_bytes(),
                file_name="template_1_outlet_umkm.csv",
                mime="text/csv",
                width="stretch",
            )
            up_file = st.file_uploader(
                "Upload file .csv atau .xlsx",
                type=["csv", "xlsx", "xls"],
                key="pos_bulk_uploader",
            )
            if up_file is not None:
                try:
                    buf = io.BytesIO(up_file.getvalue())
                    df_up = (
                        pd.read_excel(buf)
                        if up_file.name.lower().endswith((".xlsx", ".xls"))
                        else pd.read_csv(buf)
                    )
                    st.caption(f"Terdeteksi **{len(df_up):,} baris** transaksi.")
                    if st.button("📥 Simpan Data Impor ke Database", type="primary", width="stretch"):
                        ins_n = bulk_insert_dataframe(df_up, price_multiplier=1.0)
                        st.success(f"✅ {format_id_number(ins_n)} transaksi berhasil diimpor!")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Gagal memproses file: {exc}")

            st.divider()
            st.markdown("#### 🧾 15 Transaksi Terakhir")
            if raw_tx.empty:
                st.info("Belum ada riwayat transaksi.")
            else:
                recent = raw_tx.head(15).copy()
                recent["Total (Rp)"] = (recent["transaction_qty"] * recent["unit_price"]).round(0)
                recent_view = recent[
                    ["db_id", "transaction_date", "transaction_time", "product_detail", "transaction_qty", "Total (Rp)"]
                ].rename(
                    columns={
                        "db_id": "ID",
                        "transaction_date": "Tanggal",
                        "transaction_time": "Jam",
                        "product_detail": "Menu",
                        "transaction_qty": "Qty",
                    }
                )
                st.dataframe(recent_view, width="stretch", hide_index=True)

                c_d1, c_d2 = st.columns([1.2, 1.0])
                with c_d1:
                    del_id = st.number_input(
                        "Hapus ID Transaksi",
                        min_value=int(raw_tx["db_id"].min()),
                        max_value=int(raw_tx["db_id"].max()),
                        value=int(raw_tx["db_id"].iloc[0]),
                        step=1,
                        key="pos_del_id",
                    )
                with c_d2:
                    st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                    if st.button("🗑️ Hapus", width="stretch", key="pos_del_btn"):
                        if delete_transaction_by_id(int(del_id)):
                            st.success(f"ID {int(del_id)} dihapus.")
                            st.rerun()


# ==============================================================================
# TAB 3: KELOLA STOK BAHAN BAKU, EXPIRED & RESEP MENU (BOM)
# ==============================================================================
def render_inventory_and_recipe_tab() -> None:
    st.markdown(
        '<div class="section-title">Manajemen Stok Bahan Baku (Expired/FEFO) & Resep Menu</div>',
        unsafe_allow_html=True,
    )

    ing_summary = get_ingredients_summary()
    batches_df = get_ingredient_batches()
    menus_df = get_menus_with_recipes()

    sub_tab_stok, sub_tab_menu = st.tabs(
        [
            "📦 1. Input & Monitoring Stok Bahan Baku (gram / kg / ml / liter / pcs)",
            "🍹 2. Tambah Menu & Atur Takaran Resep Bahan Baku (BOM)",
        ]
    )

    # --------------------------------------------------------------------------
    # SUB-TAB 1: INPUT STOK BAHAN BAKU BARU + EXPIRED + MONITORING BATCH
    # --------------------------------------------------------------------------
    with sub_tab_stok:
        col_form, col_table = st.columns([1.0, 1.35], gap="large")

        with col_form:
            with st.container(border=True):
                st.markdown("#### ➕ Input Stok Bahan Baku Masuk")
                st.caption(
                    "Masukkan pembelian bahan baku baru lengkap dengan satuan (gram, kilogram, ml, liter, pcs) "
                    "dan tanggal kadaluarsa (Expired Date). Sistem otomatis memakai stok yang paling cepat expired lebih dulu (FEFO)."
                )

                existing_ings = ing_summary["ingredient_name"].tolist() if not ing_summary.empty else []
                ing_choice = st.selectbox(
                    "Pilih Bahan Baku (atau tambah bahan baru)",
                    options=["➕ Bahan Baku Baru..."] + existing_ings,
                    index=0 if not existing_ings else 1,
                    key="inv_ing_choice",
                )

                default_unit_idx = 0
                if ing_choice == "➕ Bahan Baku Baru...":
                    ing_name_input = st.text_input(
                        "Nama Bahan Baku Baru",
                        placeholder="contoh: Gula Aren Organik / Susu Oat / Biji Kopi Robusta",
                        key="inv_new_ing_name",
                    )
                else:
                    ing_name_input = ing_choice
                    matched_b_unit = ing_summary.loc[
                        ing_summary["ingredient_name"] == ing_choice, "base_unit"
                    ].iloc[0]
                    unit_keys = list(UNIT_CONVERSIONS.keys())
                    if matched_b_unit == "gram":
                        default_unit_idx = unit_keys.index("kilogram (kg)")
                    elif matched_b_unit == "ml":
                        default_unit_idx = unit_keys.index("liter")
                    else:
                        default_unit_idx = unit_keys.index("pcs / buah")
                    st.info(f"Satuan dasar bahan ini: **{matched_b_unit}** (bisa input dalam kg/gram atau liter/ml).")

                c_u1, c_u2 = st.columns(2)
                with c_u1:
                    qty_in = st.number_input(
                        "Jumlah Stok Masuk",
                        min_value=0.1,
                        max_value=100000.0,
                        value=2.0,
                        step=0.5,
                        key="inv_qty_in",
                    )
                with c_u2:
                    unit_in = st.selectbox(
                        "Satuan",
                        options=list(UNIT_CONVERSIONS.keys()),
                        index=default_unit_idx,
                        key="inv_unit_in",
                    )

                conv_qty, conv_base = to_base_unit(qty_in, unit_in)
                st.caption(f"🔄 Konversi sistem: **{format_id_number(conv_qty)} {conv_base}**")

                c_e1, c_e2 = st.columns(2)
                with c_e1:
                    exp_date_in = st.date_input(
                        "Tanggal Kadaluarsa (Expired)",
                        value=datetime.now().date() + timedelta(days=30),
                        key="inv_exp_date",
                    )
                with c_e2:
                    cost_total_in = st.number_input(
                        "Total Harga Beli Batch (Rp)",
                        min_value=0,
                        max_value=500_000_000,
                        value=50000,
                        step=5000,
                        help="Digunakan untuk menghitung modal bahan baku (HPP) resep menu secara akurat.",
                        key="inv_cost_total",
                    )

                min_alert_in = st.number_input(
                    f"Batas Peringatan Stok Menipis (dalam {unit_in}, opsional)",
                    min_value=0.0,
                    max_value=50000.0,
                    value=0.0,
                    step=0.5,
                    key="inv_min_alert",
                )

                if st.button("💾 Simpan Stok Bahan Baku", type="primary", width="stretch", key="inv_btn_save"):
                    try:
                        res = add_ingredient_stock_batch(
                            ingredient_name=ing_name_input,
                            input_qty=float(qty_in),
                            input_unit=unit_in,
                            expired_date=exp_date_in.strftime("%Y-%m-%d"),
                            purchase_cost_total=float(cost_total_in),
                            min_stock_input=float(min_alert_in) if min_alert_in > 0 else None,
                        )
                        st.success(
                            f"✅ Berhasil menambahkan **{res['ingredient_name']}** sebanyak "
                            f"**{format_id_number(res['qty_base'])} {res['base_unit']}** (Kode: {res['batch_code']})!"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal menyimpan stok: {exc}")

        with col_table:
            with st.container(border=True):
                st.markdown("#### 📊 Ringkasan Sisa Stok Bahan Baku Saat Ini")
                if ing_summary.empty:
                    st.info("Belum ada data bahan baku.")
                else:
                    today_d = datetime.now().date()
                    disp_ing = ing_summary.copy()
                    disp_ing["Sisa Stok"] = disp_ing.apply(
                        lambda r: format_stock_qty(float(r["total_stock_base"]), str(r["base_unit"])),
                        axis=1,
                    )
                    disp_ing["Batas Min"] = disp_ing.apply(
                        lambda r: format_stock_qty(float(r["min_stock_base"]), str(r["base_unit"])),
                        axis=1,
                    )

                    def _status_stok(row: pd.Series) -> str:
                        if float(row["total_stock_base"]) <= 0:
                            return "🔴 HABIS"
                        if float(row["total_stock_base"]) <= float(row["min_stock_base"]):
                            return "🟡 MENIPIS"
                        exp_s = row["nearest_expired"]
                        if pd.notna(exp_s) and exp_s:
                            days_left = (pd.to_datetime(exp_s).date() - today_d).days
                            if days_left < 0:
                                return "🚨 EXPIRED!"
                            if days_left <= 7:
                                return f"🟠 Exp {days_left} hari lagi"
                        return "🟢 AMAN"

                    disp_ing["Status"] = disp_ing.apply(_status_stok, axis=1)
                    disp_ing["Expired Terdekat"] = disp_ing["nearest_expired"].fillna("-")
                    disp_ing["Modal / Satuan Dasar"] = disp_ing.apply(
                        lambda r: f"Rp {r['cost_per_base_unit']:,.1f}/{r['base_unit']}",
                        axis=1,
                    )

                    st.dataframe(
                        disp_ing[
                            ["ingredient_name", "Sisa Stok", "Batas Min", "Expired Terdekat", "Status", "Modal / Satuan Dasar"]
                        ].rename(columns={"ingredient_name": "Nama Bahan Baku"}),
                        width="stretch",
                        hide_index=True,
                    )

            with st.container(border=True):
                st.markdown("#### 🗓️ Daftar Batch Stok & Tanggal Kadaluarsa (Urut FEFO)")
                if batches_df.empty:
                    st.info("Belum ada batch stok tercatat.")
                else:
                    active_batches = batches_df[batches_df["qty_remaining_base"] > 0].copy()
                    today_d = datetime.now().date()
                    active_batches["Sisa Batch"] = active_batches.apply(
                        lambda r: format_stock_qty(float(r["qty_remaining_base"]), str(r["base_unit"])),
                        axis=1,
                    )
                    active_batches["Sisa Hari Exp"] = active_batches["expired_date"].apply(
                        lambda d: f"{(pd.to_datetime(d).date() - today_d).days} hari"
                    )
                    st.dataframe(
                        active_batches[
                            ["batch_id", "batch_code", "ingredient_name", "Sisa Batch", "expired_date", "Sisa Hari Exp"]
                        ].rename(
                            columns={
                                "batch_id": "ID",
                                "batch_code": "Kode Batch",
                                "ingredient_name": "Bahan Baku",
                                "expired_date": "Tgl Expired",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                    if not active_batches.empty:
                        cb1, cb2 = st.columns([1.2, 1.0])
                        with cb1:
                            del_b_id = st.number_input(
                                "Hapus / Buang Batch Expired (ID)",
                                min_value=int(active_batches["batch_id"].min()),
                                max_value=int(active_batches["batch_id"].max()),
                                value=int(active_batches["batch_id"].iloc[0]),
                                step=1,
                                key="inv_del_batch_id",
                            )
                        with cb2:
                            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                            if st.button("🗑️ Hapus Batch", width="stretch", key="inv_del_batch_btn"):
                                if delete_batch_by_id(int(del_b_id)):
                                    st.success(f"Batch ID {int(del_b_id)} dihapus.")
                                    st.rerun()

    # --------------------------------------------------------------------------
    # SUB-TAB 2: TAMBAH MENU & ATUR TAKARAN INGREDIENT (RESEP BOM)
    # --------------------------------------------------------------------------
    with sub_tab_menu:
        if "recipe_draft" not in st.session_state:
            st.session_state["recipe_draft"] = []

        col_m_form, col_m_list = st.columns([1.05, 1.3], gap="large")

        with col_m_form:
            with st.container(border=True):
                st.markdown("#### 🍹 Tambah / Edit Menu & Takaran Bahan Baku")
                st.caption(
                    "Contoh: **Kopi Susu Gula Aren** memakai *Biji Kopi 18 gram*, *Gula Aren 25 gram*, "
                    "dan *Susu UHT 120 ml*. Setiap penjualan di Kasir otomatis mengurangi takaran tersebut."
                )

                existing_menus = menus_df["menu_name"].tolist() if not menus_df.empty else []
                menu_mode = st.selectbox(
                    "Mode Menu",
                    options=["➕ Buat Menu Baru..."] + existing_menus,
                    key="rec_menu_mode",
                )

                if menu_mode == "➕ Buat Menu Baru...":
                    m_name_in = st.text_input(
                        "Nama Menu Jual",
                        placeholder="contoh: Es Kopi Aren Creamy",
                        key="rec_new_menu_name",
                    )
                    m_cat_in = st.selectbox(
                        "Kategori Menu",
                        options=DEFAULT_POS_CATEGORIES,
                        key="rec_new_menu_cat",
                    )
                    m_price_in = st.number_input(
                        "Harga Jual di Kasir (Rp)",
                        min_value=1000,
                        max_value=50_000_000,
                        value=22000,
                        step=1000,
                        key="rec_new_menu_price",
                    )
                else:
                    m_row = menus_df[menus_df["menu_name"] == menu_mode].iloc[0]
                    m_name_in = menu_mode
                    cat_idx = (
                        DEFAULT_POS_CATEGORIES.index(m_row["category"])
                        if m_row["category"] in DEFAULT_POS_CATEGORIES
                        else 0
                    )
                    m_cat_in = st.selectbox(
                        "Kategori Menu",
                        options=DEFAULT_POS_CATEGORIES,
                        index=cat_idx,
                        key="rec_edit_menu_cat",
                    )
                    m_price_in = st.number_input(
                        "Harga Jual di Kasir (Rp)",
                        min_value=1000,
                        max_value=50_000_000,
                        value=int(m_row["selling_price"]),
                        step=1000,
                        key="rec_edit_menu_price",
                    )
                    if st.button("📥 Muat Resep Saat Ini ke Editor", width="stretch", key="rec_load_existing"):
                        det_df = get_recipe_details_for_menu(int(m_row["menu_id"]))
                        st.session_state["recipe_draft"] = [
                            {
                                "ingredient_id": int(r["ingredient_id"]),
                                "ingredient_name": str(r["ingredient_name"]),
                                "base_unit": str(r["base_unit"]),
                                "qty_required_base": float(r["qty_required_base"]),
                                "est_cost": float(r["qty_required_base"]) * float(r["cost_per_base_unit"]),
                            }
                            for _, r in det_df.iterrows()
                        ]
                        st.rerun()

                st.divider()
                st.markdown("**🧪 Tambahkan Takaran Bahan Baku (Ingredient) per 1 Porsi:**")
                if ing_summary.empty:
                    st.warning("Tambahkan bahan baku terlebih dahulu pada sub-tab 1.")
                else:
                    ing_lookup = ing_summary.set_index("ingredient_name").to_dict(orient="index")
                    sel_ing_rec = st.selectbox(
                        "Pilih Bahan Baku",
                        options=ing_summary["ingredient_name"].tolist(),
                        key="rec_sel_ing",
                    )
                    b_unit_rec = str(ing_lookup[sel_ing_rec]["base_unit"])
                    cost_per_u_rec = float(ing_lookup[sel_ing_rec]["cost_per_base_unit"])

                    c_r1, c_r2 = st.columns([1.2, 1.0])
                    with c_r1:
                        qty_takaran = st.number_input(
                            f"Takaran per Porsi ({b_unit_rec})",
                            min_value=0.1,
                            max_value=10000.0,
                            value=100.0 if b_unit_rec in {"gram", "ml"} else 1.0,
                            step=5.0 if b_unit_rec in {"gram", "ml"} else 1.0,
                            key="rec_qty_takaran",
                        )
                    with c_r2:
                        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                        if st.button("➕ Tambah Bahan ke Resep", width="stretch", key="rec_btn_add_ing"):
                            # Ganti jika bahan sama sudah ada di draft
                            draft = [
                                d
                                for d in st.session_state["recipe_draft"]
                                if d["ingredient_name"] != sel_ing_rec
                            ]
                            draft.append(
                                {
                                    "ingredient_id": int(ing_lookup[sel_ing_rec]["ingredient_id"]),
                                    "ingredient_name": sel_ing_rec,
                                    "base_unit": b_unit_rec,
                                    "qty_required_base": float(qty_takaran),
                                    "est_cost": float(qty_takaran) * cost_per_u_rec,
                                }
                            )
                            st.session_state["recipe_draft"] = draft
                            st.rerun()

                draft_list = st.session_state["recipe_draft"]
                if draft_list:
                    d_df = pd.DataFrame(draft_list)
                    est_total_hpp = float(d_df["est_cost"].sum())
                    disp_d = d_df[["ingredient_name", "qty_required_base", "base_unit", "est_cost"]].copy()
                    disp_d.columns = ["Bahan Baku", "Takaran", "Satuan", "Estimasi Modal (Rp)"]
                    st.dataframe(disp_d, width="stretch", hide_index=True)
                    st.caption(
                        f"💰 **Total Estimasi HPP Resep:** {format_rupiah(est_total_hpp)} | "
                        f"**Laba Kotor/Porsi:** {format_rupiah(float(m_price_in) - est_total_hpp)}"
                    )

                c_sv1, c_sv2 = st.columns([1.5, 1.0])
                with c_sv1:
                    if st.button("💾 Simpan Menu & Resep", type="primary", width="stretch", key="rec_btn_save_menu"):
                        try:
                            upsert_menu_and_recipe(
                                menu_name=m_name_in,
                                category=m_cat_in,
                                selling_price=float(m_price_in),
                                recipe_items=st.session_state["recipe_draft"],
                            )
                            st.session_state["recipe_draft"] = []
                            st.success(f"✅ Menu '{m_name_in}' & resep bahan bakunya berhasil disimpan!")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Gagal menyimpan menu: {exc}")
                with c_sv2:
                    if st.button("Reset Form Resep", width="stretch", key="rec_btn_reset"):
                        st.session_state["recipe_draft"] = []
                        st.rerun()

        with col_m_list:
            with st.container(border=True):
                st.markdown("#### 📋 Katalog Menu Aktif, HPP Resep & Kapasitas Porsi")
                if menus_df.empty:
                    st.info("Belum ada menu terdaftar.")
                else:
                    m_view = menus_df.copy()
                    m_view["Laba / Porsi (Rp)"] = m_view["selling_price"] - m_view["hpp_resep"]
                    m_view["Margin (%)"] = np.where(
                        m_view["selling_price"] > 0,
                        (m_view["Laba / Porsi (Rp)"] / m_view["selling_price"]) * 100.0,
                        0.0,
                    ).round(1)
                    st.dataframe(
                        m_view[
                            [
                                "menu_name",
                                "category",
                                "selling_price",
                                "hpp_resep",
                                "Laba / Porsi (Rp)",
                                "Margin (%)",
                                "max_porsi_tersedia",
                                "komposisi_resep",
                            ]
                        ].rename(
                            columns={
                                "menu_name": "Nama Menu",
                                "category": "Kategori",
                                "selling_price": "Harga Jual (Rp)",
                                "hpp_resep": "HPP Resep (Rp)",
                                "max_porsi_tersedia": "Siap Jual (Porsi)",
                                "komposisi_resep": "Takaran Bahan Baku",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )


# ==============================================================================
# TAB 4: REKOMENDASI BUNDLING PROMOSI (KURANG LAKU + BEST SELLER ANTI-RUGI)
# ==============================================================================
def render_bundling_promo_tab(
    dataset_bundle: dict[str, Any],
    outlet_name: str,
    global_cogs_offset: float,
) -> None:
    st.markdown(
        '<div class="section-title">Rekomendasi Paket Bundling Promosi (Produk Kurang Laku + Best Seller Tanpa Rugi)</div>',
        unsafe_allow_html=True,
    )

    if dataset_bundle.get("empty", True):
        st.info("Muat atau catat transaksi terlebih dahulu agar AI dapat memisahkan produk Best Seller dan Kurang Laku.")
        return

    meta = dataset_bundle["metadata"]
    pds = dataset_bundle["product_daily_store"].copy()
    bundling_rules = dataset_bundle["bundling_rules"].copy()
    sim_rules = dataset_bundle["simulator_rules"].copy()
    menus_df = get_menus_with_recipes()

    # Gunakan HPP aktual dari resep jika ada
    menu_hpp_map: dict[str, float] = {}
    if not menus_df.empty:
        for _, m in menus_df.iterrows():
            if float(m["selling_price"]) > 0 and float(m["hpp_resep"]) > 0:
                menu_hpp_map[str(m["menu_name"]).lower()] = (
                    float(m["hpp_resep"]) / float(m["selling_price"])
                )

    pds["cogs_ratio_active"] = pds.apply(
        lambda r: float(
            np.clip(
                menu_hpp_map.get(str(r["product_detail"]).lower(), float(r["cogs_ratio"]))
                + (global_cogs_offset / 100.0),
                0.05,
                0.95,
            )
        ),
        axis=1,
    )
    pds["estimated_cogs"] = pds["total_sales"] * pds["cogs_ratio_active"]
    pds["net_profit"] = pds["total_sales"] - pds["estimated_cogs"]

    abc_df = compute_abc_xyz(
        pds,
        date_min=pd.to_datetime(meta["date_min"]),
        date_max=pd.to_datetime(meta["date_max"]),
    )

    if len(abc_df) < 2:
        st.warning("Minimal diperlukan 2 produk berbeda pada data transaksi untuk menyusun rekomendasi bundling.")
        return

    # Pisahkan kelompok Best Seller (Kelas A / Volume teratas) dan Produk Kurang Laku (Kelas C/Z atau volume terbawah)
    best_sellers = abc_df[abc_df["abc_class"] == "A"].sort_values("total_qty", ascending=False)
    if best_sellers.empty:
        best_sellers = abc_df.sort_values("total_qty", ascending=False).head(3)

    slow_movers = abc_df[abc_df["is_dead_stock"] | (abc_df["abc_class"] == "C")].sort_values(
        ["total_qty", "cv"], ascending=[True, False]
    )
    if slow_movers.empty:
        slow_movers = abc_df.sort_values("total_qty", ascending=True).head(4)

    all_rules = pd.concat([bundling_rules, sim_rules], ignore_index=True).drop_duplicates(
        subset=["antecedents", "consequents"]
    )
    sku_lookup = abc_df.set_index("product_detail").to_dict(orient="index")

    c_ctrl1, c_ctrl2 = st.columns([1.2, 1.0])
    with c_ctrl1:
        min_safe_margin_pct = st.slider(
            "Target Margin Bersih Minimal Paket Promo (%)",
            min_value=10,
            max_value=45,
            value=20,
            step=1,
            help="Sistem otomatis menghitung diskon maksimal agar laba bersih tidak pernah turun di bawah persentase ini.",
        )
    with c_ctrl2:
        st.info(
            f"📌 Menampilkan rekomendasi bundling otomatis untuk **{outlet_name}** "
            f"dengan menggabungkan **{len(slow_movers)} produk kurang laku** & **{len(best_sellers)} produk Best Seller**."
        )

    # Susun kartu rekomendasi otomatis (Top 4 paket terbaik)
    st.markdown("#### 🌟 Paket Promosi Siap Tayang (Otomatis Dihitung Anti-Rugi)")
    promo_cards_data: list[dict[str, Any]] = []
    best_list = best_sellers["product_detail"].tolist()

    for idx, (_, slow_row) in enumerate(slow_movers.head(4).iterrows()):
        slow_name = str(slow_row["product_detail"])
        # Cari Best Seller yang punya Lift tertinggi dengan item kurang laku ini
        chosen_best = best_list[idx % len(best_list)]
        lift_score = 1.15
        if not all_rules.empty:
            rel = all_rules[
                ((all_rules["antecedents"] == slow_name) & (all_rules["consequents"].isin(best_list)))
                | ((all_rules["consequents"] == slow_name) & (all_rules["antecedents"].isin(best_list)))
            ].sort_values("lift", ascending=False)
            if not rel.empty:
                r0 = rel.iloc[0]
                chosen_best = str(r0["consequents"] if r0["antecedents"] == slow_name else r0["antecedents"])
                lift_score = float(r0["lift"])

        if chosen_best == slow_name and len(best_list) > 1:
            chosen_best = best_list[(idx + 1) % len(best_list)]

        info_slow = sku_lookup[slow_name]
        info_best = sku_lookup[chosen_best]

        p_slow = float(info_slow["avg_unit_price"])
        p_best = float(info_best["avg_unit_price"])
        normal_total = p_slow + p_best

        hpp_slow = p_slow * float(info_slow["cogs_ratio"])
        hpp_best = p_best * float(info_best["cogs_ratio"])
        total_hpp = hpp_slow + hpp_best

        # Hitung batas diskon maksimal aman agar margin >= min_safe_margin_pct
        target_m = min_safe_margin_pct / 100.0
        max_disc_allowed = max(0.0, (1.0 - (total_hpp / (normal_total * (1.0 - target_m)))) * 100.0)
        # Rekomendasikan diskon menarik (misal 10%-15%) tetapi tidak melampaui batas aman
        rec_disc = round(min(15.0, max_disc_allowed * 0.8), 0)
        rec_disc = max(5.0, rec_disc) if max_disc_allowed >= 5.0 else round(max_disc_allowed, 1)

        promo_price = round(normal_total * (1.0 - rec_disc / 100.0), -2)  # bulatkan ke ratusan Rupiah
        net_profit_pkg = promo_price - total_hpp
        actual_margin_pct = (net_profit_pkg / promo_price * 100.0) if promo_price > 0 else 0.0

        promo_cards_data.append(
            {
                "slow_name": slow_name,
                "slow_qty": int(info_slow["total_qty"]),
                "best_name": chosen_best,
                "best_qty": int(info_best["total_qty"]),
                "normal_total": normal_total,
                "total_hpp": total_hpp,
                "rec_disc": rec_disc,
                "max_disc_allowed": max_disc_allowed,
                "promo_price": promo_price,
                "net_profit_pkg": net_profit_pkg,
                "actual_margin_pct": actual_margin_pct,
                "lift_score": lift_score,
            }
        )

    cols_cards = st.columns(2, gap="large")
    for i, card in enumerate(promo_cards_data):
        with cols_cards[i % 2]:
            st.markdown(
                f"""
                <div class="bundle-promo-card">
                    <div style="margin-bottom:8px;">
                        <span class="bundle-tag tag-slow">KURANG LAKU ({card['slow_qty']} terjual)</span>
                        <span style="color:#9CA3AF; font-weight:700;"> + </span>
                        <span class="bundle-tag tag-best">BEST SELLER ({card['best_qty']} terjual)</span>
                    </div>
                    <h4 style="margin:4px 0 8px 0; color:{COLORS['text']};">
                        Paket Hemat: {card['best_name']} + {card['slow_name']}
                    </h4>
                    <div style="font-size:0.88rem; color:#D1D5DB; line-height:1.6;">
                        • Harga Normal Satuan: <del>{format_rupiah(card['normal_total'])}</del><br>
                        • <b>Harga Rekomendasi Paket (-{card['rec_disc']:.0f}%):</b>
                          <span style="color:{COLORS['emerald']}; font-size:1.05rem; font-weight:800;">
                            {format_rupiah(card['promo_price'])}
                          </span>
                          (Hemat {format_rupiah(card['normal_total'] - card['promo_price'])})<br>
                        • Modal Bahan (HPP): {format_rupiah(card['total_hpp'])} |
                          <b>Untung Bersih: {format_rupiah(card['net_profit_pkg'])}/paket ({card['actual_margin_pct']:.1f}%)</b><br>
                        • Batas Diskon Maksimal Anti-Rugi: <b>{card['max_disc_allowed']:.1f}%</b>
                          (Skor Lift: {card['lift_score']:.2f}x)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### 🎛️ Simulator Kustom Paket Bundling (Uji Kombinasi & Diskon Sendiri)")
    s_left, s_right = st.columns([1.0, 1.25], gap="large")
    with s_left:
        with st.container(border=True):
            sel_slow = st.selectbox(
                "1. Pilih Produk Kurang Laku",
                options=slow_movers["product_detail"].tolist(),
                format_func=lambda s: f"{s} ({int(sku_lookup[s]['total_qty'])} terjual)",
                key="sim_custom_slow",
            )
            sel_best = st.selectbox(
                "2. Gabungkan dengan Produk Best Seller",
                options=[b for b in best_sellers["product_detail"].tolist() if b != sel_slow]
                or abc_df["product_detail"].tolist(),
                format_func=lambda b: f"{b} ({int(sku_lookup[b]['total_qty'])} terjual)",
                key="sim_custom_best",
            )
            custom_disc = st.slider(
                "3. Atur Persentase Diskon Promo (%)",
                min_value=0,
                max_value=35,
                value=12,
                step=1,
                key="sim_custom_disc",
            )

    inf_s = sku_lookup[sel_slow]
    inf_b = sku_lookup[sel_best]
    norm_p = float(inf_s["avg_unit_price"]) + float(inf_b["avg_unit_price"])
    tot_c = (float(inf_s["avg_unit_price"]) * float(inf_s["cogs_ratio"])) + (
        float(inf_b["avg_unit_price"]) * float(inf_b["cogs_ratio"])
    )
    disc_p = norm_p * (1.0 - custom_disc / 100.0)
    prof_p = disc_p - tot_c
    marg_p = (prof_p / disc_p * 100.0) if disc_p > 0 else 0.0

    with s_right:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Harga Normal", format_rupiah(norm_p))
            c2.metric(f"Harga Paket (-{custom_disc}%)", format_rupiah(disc_p), f"Hemat {format_rupiah(norm_p - disc_p)}")
            c3.metric(
                "Laba Bersih / Paket",
                format_rupiah(prof_p),
                f"Margin {marg_p:.1f}%",
                delta_color="normal" if prof_p > 0 and marg_p >= min_safe_margin_pct else "inverse",
            )

            if prof_p <= 0:
                st.markdown(
                    f"""
                    <div class="alert-card alert-red">
                        <b>🚨 RUGI ({format_rupiah(prof_p)}/paket)!</b> Diskon {custom_disc}% membuat harga jual
                        lebih rendah dari modal bahan baku ({format_rupiah(tot_c)}). Turunkan diskon segera!
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif marg_p < min_safe_margin_pct:
                st.markdown(
                    f"""
                    <div class="alert-card alert-amber">
                        <b>⚠️ MARGIN DI BAWAH TARGET ({marg_p:.1f}% &lt; {min_safe_margin_pct}%)</b><br>
                        Masih untung <b>{format_rupiah(prof_p)}/paket</b>, namun margin tipis.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="alert-card alert-green">
                        <b>✅ AMAN & MENGUNTUNGKAN (Margin {marg_p:.1f}%)</b><br>
                        Paket <b>{sel_best} + {sel_slow}</b> memberi keuntungan bersih
                        <b>{format_rupiah(prof_p)}/paket</b> tanpa menggerus modal!
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ==============================================================================
# MAIN APPLICATION ENTRYPOINT
# ==============================================================================
def main() -> None:
    init_db()
    inject_custom_css()

    data_sig = get_data_signature()
    dataset_bundle = compute_ai_bundle(data_sig)
    is_empty_db = dataset_bundle.get("empty", True)

    with st.sidebar:
        st.markdown("### 🏪 Profil Outlet UMKM (1 Outlet)")
        outlet_name = st.text_input(
            "Nama Outlet",
            value="Kopi Senja - Sleman",
            key="outlet_name_input",
        ).strip() or "Kopi Senja - Sleman"

        st.divider()
        st.markdown("### 📂 Dataset 1 Outlet")
        if st.button(
            "✨ Muat Dataset 1 Outlet (Kopi Senja)",
            type="primary" if is_empty_db else "secondary",
            width="stretch",
            key="sb_load_1outlet",
        ):
            try:
                cnt = load_single_outlet_demo_to_db()
                st.success(f"✅ {format_id_number(cnt)} transaksi 1 outlet berhasil dimuat!")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal memuat dataset: {exc}")

        if not is_empty_db:
            meta = dataset_bundle["metadata"]
            all_categories = meta["categories"]

            st.divider()
            st.markdown("### 🔎 Filter & Kalibrasi")
            selected_categories = st.multiselect(
                "Filter Kategori Produk",
                options=all_categories,
                default=all_categories,
            )
            if not selected_categories:
                selected_categories = all_categories

            global_cogs_offset = st.slider(
                "Simulasi Perubahan Harga Bahan (% poin)",
                min_value=-15,
                max_value=20,
                value=0,
                step=1,
            )

            st.caption(
                f"📍 Outlet Aktif: **{outlet_name}**  \n"
                f"📅 Periode: **{meta['date_min']}** s.d. **{meta['date_max']}**  \n"
                f"🧾 Total Transaksi: **{format_id_number(meta['total_rows_cleaned'])}** baris"
            )

            with st.expander("⚙️ Reset Data Transaksi"):
                chk = st.checkbox("Konfirmasi hapus riwayat transaksi", key="sb_chk_reset")
                if st.button("♻️ Kosongkan Transaksi", disabled=not chk, width="stretch"):
                    clear_transactions()
                    st.rerun()
        else:
            selected_categories = []
            all_categories = []
            global_cogs_offset = 0

    badge_tx = (
        "0 TRANSAKSI"
        if is_empty_db
        else f"{format_id_number(dataset_bundle['metadata']['total_rows_cleaned'])} TRANSAKSI"
    )
    st.markdown(
        f"""
        <div class="exec-header">
            <div style="margin-bottom: 6px;">
                <span class="exec-badge">AI & CODING DASHBOARD CHALLENGE 2026</span>
                <span class="exec-badge">SUBTEMA: EKONOMI & UMKM</span>
                <span class="exec-badge">1 OUTLET: {outlet_name.upper()}</span>
                <span class="exec-badge">{badge_tx}</span>
            </div>
            <h1 class="exec-title">SmartStock <span style="color:#159B8B">& Promo-AI</span></h1>
            <p class="exec-subtitle">
                Pusat kendali operasional UMKM · Prediksi permintaan · Optimasi stok · Promosi berbasis data
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📋 Informasi Riset, Metadata Dataset & Deklarasi Data Sintetik (Ketentuan Guidebook)", expanded=False):
        c_info1, c_info2 = st.columns(2, gap="large")
        with c_info1:
            st.markdown(
                """
                **1. Permasalahan & Pertanyaan Analisis**
                - **Urgensi Masalah:** Pelaku UMKM kedai kopi sering mengalami *overstock* bahan baku mudah rusak (*perishable*) sekaligus kehabisan stok menu terlaris saat jam sibuk akibat pencatatan stok manual yang terpisah dari kasir.
                - **Pertanyaan Analisis:**
                  1. Produk mana yang menjadi kontributor utama omzet vs stok mengendap (Segmentasi ABC-XYZ)?
                  2. Kapan jendela jam sibuk harian dan berapa target *safety stock* 14 hari ke depan (Holt-Winters)?
                  3. Kombinasi paket bundling apa yang efektif mendorong produk lambat tanpa menggerus margin HPP (FP-Growth)?
                """
            )
        with c_info2:
            if not is_empty_db:
                meta_ui = dataset_bundle["metadata"]
                info_ds_text = (
                    f"- **Periode Data Aktif:** `{meta_ui['date_min']}` s.d. `{meta_ui['date_max']}` "
                    f"({format_id_number(meta_ui['total_rows_cleaned'])} baris transaksi bersih)\n"
                    "- **Variabel Utama:** `transaction_date`, `transaction_time`, `product_detail`, "
                    "`product_category`, `transaction_qty`, `unit_price`, serta komposisi resep BOM & batch FEFO.\n"
                )
            else:
                info_ds_text = "- **Status Database:** Kosong (Klik *Muat Dataset 1 Outlet* di sidebar atau input via Kasir POS).\n"

            st.markdown(
                f"""
                **2. Sumber Data & Deklarasi Data Sintetik**
                {info_ds_text}
                - **Referensi Sumber Publik:** Pola transaksi ritel kedai kopi diadaptasi dari dataset publik *Coffee Shop Sales* (Maven Analytics / Kaggle).
                - **Deklarasi Data Sintetik:** Dataset `dataset_1_outlet_umkm.xlsx` dan `smartstock.db` memuat **data sintetik/simulasi terkalibrasi** (skala mata uang Rupiah, 1 outlet simulasi *Kopi Senja - Sleman*, tanpa data pribadi/PII pelanggan) yang digunakan khusus untuk mendemonstrasikan integrasi POS, pemotongan resep BOM otomatis, dan pemodelan AI.
                """
            )

    st.markdown('<div class="nav-caption">Navigasi utama</div>', unsafe_allow_html=True)
    active_page = st.radio(
        "Navigasi utama",
        ["📊 Dashboard Analitik", "🧾 Kasir POS", "📦 Stok & Resep", "🎁 Bundling Promo"],
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation",
    )

    if active_page == "🧾 Kasir POS":
        render_pos_cashier_tab(
            outlet_name=outlet_name,
            raw_tx=dataset_bundle.get("raw_tx", pd.DataFrame()),
        )

    elif active_page == "📦 Stok & Resep":
        render_inventory_and_recipe_tab()

    elif active_page == "🎁 Bundling Promo":
        render_bundling_promo_tab(
            dataset_bundle=dataset_bundle,
            outlet_name=outlet_name,
            global_cogs_offset=global_cogs_offset,
        )

    elif active_page == "📊 Dashboard Analitik":
        render_dashboard_tab(
            dataset_bundle=dataset_bundle,
            outlet_name=outlet_name,
            selected_categories=selected_categories,
            all_categories=all_categories,
            global_cogs_offset=global_cogs_offset,
        )


if __name__ == "__main__":
    main()
