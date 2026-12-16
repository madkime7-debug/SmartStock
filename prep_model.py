"""
prep_model.py
-------------
Pipeline prapemrosesan data, feature engineering, dan pelatihan model AI
untuk SmartStock & Promo-AI:
  1. Data Cleaning & Feature Engineering (datetime, COGS, Net Profit, Basket_ID)
  2. Mesin AI 1: Segmentasi Inventori ABC-XYZ (Profit Contribution x Demand Stability CV)
  3. Mesin AI 2: Market Basket Analysis menggunakan FP-Growth (MLxtend)
  4. Mesin AI 3: Time-Series Forecasting (Holt-Winters) & Safety Stock Logistik

Dapat dijalankan langsung via CLI (`python prep_model.py`) maupun diimpor oleh `app.py`.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ==============================================================================
# KONFIGURASI DEFAULT
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_FILE = BASE_DIR / "SmartStock_UMKM_Pro_dataset_1_outlet_umkm.xlsx"
DEFAULT_OUTPUT_DIR = BASE_DIR / "processed_data"

REQUIRED_COLUMNS = [
    "transaction_id",
    "transaction_date",
    "transaction_time",
    "transaction_qty",
    "store_id",
    "store_location",
    "product_id",
    "unit_price",
    "product_category",
    "product_type",
    "product_detail",
]

# Rasio HPP (COGS) default berdasarkan product_category (case-insensitive)
DEFAULT_COGS_MAP: dict[str, float] = {
    "coffee": 0.35,
    "tea": 0.35,
    "drinking chocolate": 0.40,
    "flavours": 0.45,
    "bakery": 0.50,
    "coffee beans": 0.60,
    "loose tea": 0.60,
    "branded": 0.60,
    "packaged chocolate": 0.55,
    # Kategori berbahasa Indonesia untuk input kasir UMKM langsung
    "kopi": 0.35,
    "kopi seduh": 0.35,
    "teh": 0.35,
    "teh seduh": 0.35,
    "minuman": 0.38,
    "cokelat seduh": 0.40,
    "sirup & perisa": 0.45,
    "roti & kue": 0.50,
    "makanan": 0.50,
    "makanan berat": 0.52,
    "snack": 0.45,
    "biji kopi": 0.60,
    "teh daun": 0.60,
    "merchandise toko": 0.60,
    "cokelat kemasan": 0.55,
    "lainnya": 0.45,
}
DEFAULT_FALLBACK_COGS = 0.45

# Parameter Safety Stock (95% Service Level, Lead Time 2 hari)
Z_SCORE_95 = 1.65
LEAD_TIME_DAYS = 2
FORECAST_HORIZON_DAYS = 14
TEST_SPLIT_DAYS = 14


# ==============================================================================
# 1. DATA LOADING, CLEANING & FEATURE ENGINEERING
# ==============================================================================
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisasi nama kolom agar toleran terhadap spasi/kapitalisasi pada file upload."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Sediakan fallback ringan jika beberapa kolom opsional tidak ada pada CSV custom
    if "transaction_id" not in df.columns:
        df["transaction_id"] = np.arange(1, len(df) + 1)
    if "store_id" not in df.columns and "store_location" in df.columns:
        df["store_id"] = pd.factorize(df["store_location"])[0] + 1
    if "product_id" not in df.columns and "product_detail" in df.columns:
        df["product_id"] = pd.factorize(df["product_detail"])[0] + 1
    if "product_type" not in df.columns and "product_category" in df.columns:
        df["product_type"] = df["product_category"]
    if "store_location" not in df.columns:
        df["store_location"] = "Cabang Utama"
        df["store_id"] = 1

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan pada dataset: {', '.join(missing)}. "
            f"Kolom wajib: {', '.join(REQUIRED_COLUMNS)}"
        )
    return df


def load_raw_dataset(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Membaca dataset dari DataFrame, .xlsx, atau .csv."""
    if isinstance(source, pd.DataFrame):
        return source.copy()

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {path.resolve()}")

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Format file tidak didukung: {suffix}. Gunakan .xlsx atau .csv")


def clean_and_engineer_features(
    df_raw: pd.DataFrame,
    cogs_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Membersihkan data transaksi dan melakukan feature engineering:
    - Hapus duplikat & null, filter transaction_qty > 0 dan unit_price > 0
    - Gabung transaction_date + transaction_time menjadi datetime
    - Ekstrak Day_Name, Is_Weekend (Jumat-Minggu), Hour
    - Hitung Total_Sales, Estimated_COGS, Net_Profit
    - Bentuk Basket_ID per store_id + tanggal + jam:menit
    """
    df = normalize_columns(df_raw)
    df = df.drop_duplicates().copy()

    core_cols = [
        "transaction_date",
        "transaction_time",
        "transaction_qty",
        "store_id",
        "store_location",
        "unit_price",
        "product_category",
        "product_detail",
    ]
    df = df.dropna(subset=core_cols).copy()

    df["transaction_qty"] = pd.to_numeric(df["transaction_qty"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df = df.dropna(subset=["transaction_qty", "unit_price"]).copy()
    df = df[(df["transaction_qty"] > 0) & (df["unit_price"] > 0)].copy()

    if df.empty:
        raise ValueError("Tidak ada baris transaksi valid setelah pembersihan data.")

    # Bersihkan kolom string
    for col in ["store_location", "product_category", "product_type", "product_detail"]:
        df[col] = df[col].astype(str).str.strip()

    # Gabungkan transaction_date dan transaction_time menjadi datetime
    date_parsed = pd.to_datetime(df["transaction_date"], errors="coerce")
    time_str = df["transaction_time"].astype(str).str.strip()
    dt_combined = pd.to_datetime(
        date_parsed.dt.strftime("%Y-%m-%d") + " " + time_str,
        errors="coerce",
    )
    # Fallback jika transaction_time kosong/aneh -> gunakan tanggal saja
    dt_combined = dt_combined.fillna(date_parsed)
    df = df.loc[dt_combined.notna()].copy()
    dt_combined = dt_combined.loc[df.index]

    df["transaction_datetime"] = dt_combined
    df["transaction_day"] = dt_combined.dt.normalize()
    df["Day_Num"] = dt_combined.dt.day_of_week  # 0=Mon .. 6=Sun
    day_names_id = {
        0: "Senin",
        1: "Selasa",
        2: "Rabu",
        3: "Kamis",
        4: "Jumat",
        5: "Sabtu",
        6: "Minggu",
    }
    df["Day_Name"] = df["Day_Num"].map(day_names_id)
    # Akhir pekan UMKM kuliner: Jumat (4), Sabtu (5), Minggu (6)
    df["Is_Weekend"] = df["Day_Num"] >= 4
    df["Hour"] = dt_combined.dt.hour

    # Finansial & simulasi HPP default
    active_cogs_map = {k.lower(): v for k, v in (cogs_map or DEFAULT_COGS_MAP).items()}
    df["Total_Sales"] = df["transaction_qty"] * df["unit_price"]
    df["COGS_Ratio"] = (
        df["product_category"]
        .str.lower()
        .map(active_cogs_map)
        .fillna(DEFAULT_FALLBACK_COGS)
    )
    df["Estimated_COGS"] = df["Total_Sales"] * df["COGS_Ratio"]
    df["Net_Profit"] = df["Total_Sales"] - df["Estimated_COGS"]

    # Utamakan identifier struk/order yang benar-benar tersedia.
    # Jangan gunakan transaction_id jika sumber memberi ID unik per baris produk.
    receipt_col = next((c for c in ["receipt_id", "order_id", "basket_id"] if c in df.columns), None)
    if receipt_col:
        df["Basket_ID"] = (
            df["store_id"].astype(str) + "_" + df[receipt_col].astype(str).str.strip()
        )
        df.attrs["basket_id_method"] = f"explicit_{receipt_col}"
    else:
        # Fallback hanya pendekatan: beberapa struk yang dibuat pada menit sama
        # dapat tergabung. Hasil FP-Growth wajib diberi batasan ini.
        df["Basket_ID"] = (
            df["store_id"].astype(str)
            + "_"
            + df["transaction_datetime"].dt.strftime("%Y-%m-%d_%H:%M")
        )
        df.attrs["basket_id_method"] = "inferred_store_datetime_minute_not_verified_receipt"

    return df


# ==============================================================================
# 2. MESIN AI 1 — SEGMENTASI INVENTORI ABC-XYZ
# ==============================================================================
def compute_abc_xyz(
    df_daily_prod: pd.DataFrame,
    date_min: pd.Timestamp | None = None,
    date_max: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Menghitung segmentasi ABC-XYZ dari tabel agregasi harian per produk.
    Dapat dipanggil langsung oleh `prep_model.py` maupun secara dinamis di `app.py`
    ketika user menggeser filter cabang, kategori, atau slider HPP.
    """
    if df_daily_prod.empty:
        return pd.DataFrame()

    if date_min is None:
        date_min = pd.to_datetime(df_daily_prod["transaction_date"]).min()
    if date_max is None:
        date_max = pd.to_datetime(df_daily_prod["transaction_date"]).max()

    all_days = pd.date_range(date_min, date_max, freq="D")
    n_total_days = max(len(all_days), 1)

    # Agregasi total per SKU (product_detail)
    sku_daily = (
        df_daily_prod.groupby(["product_detail", "transaction_date"], as_index=False)
        .agg(total_qty=("total_qty", "sum"))
    )
    pivot_qty = (
        sku_daily.pivot(index="product_detail", columns="transaction_date", values="total_qty")
        .reindex(columns=all_days, fill_value=0.0)
        .fillna(0.0)
    )

    daily_mean = pivot_qty.mean(axis=1)
    daily_std = pivot_qty.std(axis=1, ddof=1).fillna(0.0)
    active_days = (pivot_qty > 0).sum(axis=1)

    cv_series = pd.Series(
        np.where(daily_mean > 0, daily_std / daily_mean, 999.0),
        index=pivot_qty.index,
    )

    # Agregasi metrik komersial
    agg = (
        df_daily_prod.groupby("product_detail", as_index=False)
        .agg(
            product_category=("product_category", "first"),
            product_type=("product_type", "first"),
            total_qty=("total_qty", "sum"),
            total_sales=("total_sales", "sum"),
            estimated_cogs=("estimated_cogs", "sum"),
            net_profit=("net_profit", "sum"),
        )
    )
    agg["avg_unit_price"] = np.where(
        agg["total_qty"] > 0, agg["total_sales"] / agg["total_qty"], 0.0
    )
    agg["cogs_ratio"] = np.where(
        agg["total_sales"] > 0, agg["estimated_cogs"] / agg["total_sales"], DEFAULT_FALLBACK_COGS
    )
    agg["unit_net_margin"] = np.where(
        agg["total_qty"] > 0, agg["net_profit"] / agg["total_qty"], 0.0
    )
    agg["margin_pct"] = np.where(
        agg["total_sales"] > 0, (agg["net_profit"] / agg["total_sales"]) * 100.0, 0.0
    )

    agg["daily_mean_qty"] = agg["product_detail"].map(daily_mean).fillna(0.0)
    agg["daily_std_qty"] = agg["product_detail"].map(daily_std).fillna(0.0)
    agg["active_days"] = agg["product_detail"].map(active_days).fillna(0).astype(int)
    agg["cv"] = agg["product_detail"].map(cv_series).fillna(999.0)
    agg["safety_stock_units"] = Z_SCORE_95 * agg["daily_std_qty"] * np.sqrt(LEAD_TIME_DAYS)

    # Urutkan berdasarkan kontribusi profit terbesar -> ABC
    agg = agg.sort_values("net_profit", ascending=False).reset_index(drop=True)
    total_profit = agg["net_profit"].sum()
    if total_profit > 0:
        agg["profit_share_pct"] = (agg["net_profit"] / total_profit) * 100.0
        agg["cum_profit_pct"] = agg["net_profit"].cumsum() / total_profit
    else:
        agg["profit_share_pct"] = 0.0
        agg["cum_profit_pct"] = 1.0

    # Pastikan item teratas tidak langsung meloncat keluar dari kelas A pada dataset kecil
    prev_cum = agg["cum_profit_pct"].shift(1, fill_value=0.0)
    agg["abc_class"] = np.where(
        (agg["cum_profit_pct"] <= 0.75) | (prev_cum < 0.75) & (agg.index == 0),
        "A",
        np.where(agg["cum_profit_pct"] <= 0.92, "B", "C"),
    )

    # XYZ berdasarkan kestabilan CV atau frekuensi sangat rendah
    min_active_threshold = max(2, int(0.10 * n_total_days)) if n_total_days >= 14 else 1
    agg["xyz_class"] = np.where(
        (agg["cv"] > 1.0) | (agg["active_days"] < min_active_threshold),
        "Z",
        np.where(agg["cv"] <= 0.5, "X", "Y"),
    )

    agg["segment"] = agg["abc_class"] + agg["xyz_class"]

    segment_group_map = {
        "AX": "Produk Bintang (AX)",
        "BX": "Stabil (BX/CX)",
        "CX": "Stabil (BX/CX)",
        "AY": "Fluktuatif (AY/BY/CY/AZ)",
        "BY": "Fluktuatif (AY/BY/CY/AZ)",
        "CY": "Fluktuatif (AY/BY/CY/AZ)",
        "AZ": "Fluktuatif (AY/BY/CY/AZ)",
        "BZ": "Dead Stock (BZ/CZ)",
        "CZ": "Dead Stock (BZ/CZ)",
    }
    agg["segment_group"] = agg["segment"].map(segment_group_map).fillna("Fluktuatif (AY/BY/CY/AZ)")
    agg["is_dead_stock"] = agg["segment"].isin(["CZ", "BZ"])

    return agg


# ==============================================================================
# 3. MESIN AI 2 — MARKET BASKET ANALYSIS (FP-GROWTH)
# ==============================================================================
def _extract_rules_at_support(
    ohe_df: pd.DataFrame,
    min_support: float,
) -> pd.DataFrame:
    """Ekstrak aturan asosiasi 1-to-1 dengan lift > 1.0 pada min_support tertentu."""
    freq_items = fpgrowth(ohe_df, min_support=min_support, use_colnames=True)
    if freq_items.empty or len(freq_items) < 2:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    rules = association_rules(freq_items, metric="lift", min_threshold=1.0001)
    if rules.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    # Fokus ke pasangan 1 produk -> 1 produk agar mudah dieksekusi di paket bundling UMKM
    rules = rules[
        (rules["antecedents"].apply(len) == 1)
        & (rules["consequents"].apply(len) == 1)
    ].copy()

    if rules.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    rules["antecedents"] = rules["antecedents"].apply(lambda fs: next(iter(fs)))
    rules["consequents"] = rules["consequents"].apply(lambda fs: next(iter(fs)))
    rules = rules[rules["antecedents"] != rules["consequents"]].copy()

    rules = (
        rules[["antecedents", "consequents", "support", "confidence", "lift"]]
        .sort_values(["lift", "confidence"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return rules


def run_market_basket_fpgrowth(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menjalankan FP-Growth pada transaksi multi-item:
    - `bundling_rules`: min_support adaptif (0.005 -> 0.002 -> fallback) agar menghasilkan
      minimal 20-50 aturan asosiasi berkualitas tinggi (lift > 1.0).
    - `simulator_rules`: dukungan lebih luas (min_support lebih rendah) agar produk Dead Stock
      (CZ/BZ) tetap mendapatkan rekomendasi pasangan berbasis data di simulator.
    """
    empty_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    baskets = df.groupby("Basket_ID")["product_detail"].apply(lambda s: list(set(s)))
    multi_baskets = baskets[baskets.apply(len) > 1].tolist()

    if len(multi_baskets) < 5:
        return pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols)

    te = TransactionEncoder()
    te_ary = te.fit(multi_baskets).transform(multi_baskets)
    ohe_df = pd.DataFrame(te_ary, columns=te.columns_)

    # 1. Pencarian min_support adaptif untuk bundling_rules.csv (target 20-50+ rules)
    support_candidates = [0.005, 0.004, 0.003, 0.0025, 0.002, 0.0015, 0.001, 0.0005]
    best_rules = pd.DataFrame(columns=empty_cols)

    for sup in support_candidates:
        candidate = _extract_rules_at_support(ohe_df, min_support=sup)
        if len(candidate) > len(best_rules):
            best_rules = candidate
        if 20 <= len(candidate) <= 60:
            best_rules = candidate
            break
        if len(candidate) > 60 and sup <= 0.005:
            best_rules = candidate.head(50).reset_index(drop=True)
            break

    # 2. Rules yang lebih luas untuk simulator (menjangkau item slow-moving)
    sim_rules = best_rules.copy()
    for sup_deep in [0.001, 0.0005, 0.0003]:
        if len(multi_baskets) < 200 and sup_deep < 0.001:
            break
        deep_candidate = _extract_rules_at_support(ohe_df, min_support=sup_deep)
        if len(deep_candidate) > len(sim_rules):
            sim_rules = deep_candidate
        if len(sim_rules) >= 350:
            break

    return best_rules.reset_index(drop=True), sim_rules.reset_index(drop=True)


# ==============================================================================
# 4. MESIN AI 3 — TIME-SERIES FORECASTING & SAFETY STOCK (HOLT-WINTERS)
# ==============================================================================
def _fit_holtwinters_series(series: pd.Series, horizon: int) -> tuple[np.ndarray, float]:
    """Melatih Holt-Winters dengan fallback aman bila panjang data historis pendek."""
    y = series.astype(float).clip(lower=0.0)
    n = len(y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)

        if n >= 14 and y.nunique() > 1:
            try:
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=7,
                    initialization_method="estimated",
                ).fit(optimized=True)
                forecast = np.asarray(model.forecast(horizon), dtype=float)
                resid_std = float(np.std(model.resid, ddof=1)) if len(model.resid) > 1 else float(np.std(y))
                return np.clip(forecast, 0.0, None), max(resid_std, 0.0)
            except Exception:
                pass

        if n >= 4:
            try:
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    seasonal=None,
                    initialization_method="estimated",
                ).fit(optimized=True)
                forecast = np.asarray(model.forecast(horizon), dtype=float)
                resid_std = float(np.std(model.resid, ddof=1)) if len(model.resid) > 1 else float(np.std(y))
                return np.clip(forecast, 0.0, None), max(resid_std, 0.0)
            except Exception:
                pass

    mean_val = float(y.mean()) if n > 0 else 0.0
    std_val = float(y.std(ddof=1)) if n > 1 else 0.0
    return np.full(horizon, max(mean_val, 0.0)), max(std_val, 0.0)


def _forecast_single_scope(
    daily_df: pd.DataFrame,
    scope_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Menjalankan backtest 14 hari + forecast 14 hari + Safety Stock untuk 1 scope/cabang."""
    daily = daily_df.sort_index()
    sales_series = daily["sales"].astype(float)
    qty_series = daily["qty"].astype(float)

    n_days = len(sales_series)
    test_len = min(TEST_SPLIT_DAYS, max(3, n_days // 4)) if n_days >= 10 else 0

    # Train-test split untuk evaluasi MAPE & RMSE
    if test_len >= 3 and (n_days - test_len) >= 14:
        train_s = sales_series.iloc[:-test_len]
        test_s = sales_series.iloc[-test_len:]
        pred_test_s, _ = _fit_holtwinters_series(train_s, test_len)

        actual = test_s.to_numpy(dtype=float)
        predicted = np.asarray(pred_test_s, dtype=float)
        non_zero_mask = actual > 0
        # MAPE hanya bermakna pada observasi aktual > 0; jangan menyamakan
        # metrik yang tidak dapat dihitung dengan error 0.
        mape = (
            float(mean_absolute_percentage_error(actual[non_zero_mask], predicted[non_zero_mask]) * 100.0)
            if non_zero_mask.any() else None
        )
        mae = float(mean_absolute_error(actual, predicted))
        rmse = float(root_mean_squared_error(actual, predicted))
        denom = float(np.abs(actual).sum())
        wape = float(np.abs(actual - predicted).sum() / denom * 100.0) if denom > 0 else None
        smape_denom = np.abs(actual) + np.abs(predicted)
        smape_mask = smape_denom > 0
        smape = (
            float(np.mean(2.0 * np.abs(actual[smape_mask] - predicted[smape_mask]) / smape_denom[smape_mask]) * 100.0)
            if smape_mask.any() else None
        )
        # Baseline naif: prediksi setiap hari = penjualan hari sebelumnya.
        naive_pred = train_s.iloc[-1] * np.ones(len(test_s), dtype=float)
        naive_mae = float(mean_absolute_error(actual, naive_pred))
    else:
        mape = mae = rmse = wape = smape = naive_mae = None

    # Latih ulang pada seluruh data historis untuk proyeksi 14 hari ke depan
    fc_sales, resid_std_s = _fit_holtwinters_series(sales_series, FORECAST_HORIZON_DAYS)
    fc_qty, _ = _fit_holtwinters_series(qty_series, FORECAST_HORIZON_DAYS)

    # Safety Stock standar logistik
    daily_mean_sales = float(sales_series.mean())
    daily_std_sales = float(sales_series.std(ddof=1)) if n_days > 1 else 0.0
    daily_mean_qty = float(qty_series.mean())
    daily_std_qty = float(qty_series.std(ddof=1)) if n_days > 1 else 0.0

    safety_stock_sales = float(Z_SCORE_95 * daily_std_sales * np.sqrt(LEAD_TIME_DAYS))
    safety_stock_qty = float(Z_SCORE_95 * daily_std_qty * np.sqrt(LEAD_TIME_DAYS))

    # Susun DataFrame historis + forecast
    hist_df = pd.DataFrame(
        {
            "store_location": scope_name,
            "date": sales_series.index,
            "type": "actual",
            "sales": sales_series.values,
            "qty": qty_series.values,
            "yhat_lower": sales_series.values,
            "yhat_upper": sales_series.values,
            "safety_stock_sales": safety_stock_sales,
            "safety_stock_qty": safety_stock_qty,
        }
    )

    last_date = pd.to_datetime(sales_series.index.max())
    future_dates = pd.date_range(
        last_date + pd.Timedelta(days=1),
        periods=FORECAST_HORIZON_DAYS,
        freq="D",
    )
    horizon_steps = np.arange(1, FORECAST_HORIZON_DAYS + 1)
    # Pita kepercayaan 95% melebar secara bertahap seiring horizon
    ci_error = 1.96 * resid_std_s * np.sqrt(1.0 + 0.06 * (horizon_steps - 1))

    fc_df = pd.DataFrame(
        {
            "store_location": scope_name,
            "date": future_dates,
            "type": "forecast",
            "sales": np.round(fc_sales, 2),
            "qty": np.round(fc_qty, 2),
            "yhat_lower": np.round(np.clip(fc_sales - ci_error, 0.0, None), 2),
            "yhat_upper": np.round(fc_sales + ci_error, 2),
            "safety_stock_sales": safety_stock_sales,
            "safety_stock_qty": safety_stock_qty,
        }
    )

    combined_df = pd.concat([hist_df, fc_df], ignore_index=True)

    # Hitung pertumbuhan proyeksi dibanding 14 hari historis terakhir
    last_14d_sales = float(sales_series.tail(FORECAST_HORIZON_DAYS).sum())
    forecast_14d_sales = float(fc_sales.sum())
    delta_14d_pct = (
        ((forecast_14d_sales - last_14d_sales) / last_14d_sales) * 100.0
        if last_14d_sales > 0
        else 0.0
    )

    metrics = {
        "mape_pct": round(mape, 2) if mape is not None else None,
        "mae": round(mae, 2) if mae is not None else None,
        "rmse": round(rmse, 2) if rmse is not None else None,
        "wape_pct": round(wape, 2) if wape is not None else None,
        "smape_pct": round(smape, 2) if smape is not None else None,
        "naive_mae": round(naive_mae, 2) if naive_mae is not None else None,
        "model_beats_naive_mae": bool(mae < naive_mae) if mae is not None and naive_mae is not None else None,
        "evaluation_status": "evaluated_holdout" if mae is not None else "insufficient_history",
        "daily_mean_sales": round(daily_mean_sales, 2),
        "daily_std_sales": round(daily_std_sales, 2),
        "daily_mean_qty": round(daily_mean_qty, 2),
        "daily_std_qty": round(daily_std_qty, 2),
        "safety_stock_sales": round(safety_stock_sales, 2),
        "safety_stock_qty": round(safety_stock_qty, 2),
        "forecast_14d_total_sales": round(forecast_14d_sales, 2),
        "forecast_14d_total_qty": round(float(fc_qty.sum()), 2),
        "last_14d_actual_sales": round(last_14d_sales, 2),
        "forecast_delta_pct": round(delta_14d_pct, 2),
        "z_score": Z_SCORE_95,
        "lead_time_days": LEAD_TIME_DAYS,
        "test_split_days": test_len,
        "history_days": n_days,
    }
    return combined_df, metrics


def run_forecasting_all_scopes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Menjalankan Holt-Winters Forecasting untuk All Locations dan setiap cabang."""
    min_date = df["transaction_day"].min()
    max_date = df["transaction_day"].max()
    full_range = pd.date_range(min_date, max_date, freq="D")

    all_forecasts: list[pd.DataFrame] = []
    all_metrics: dict[str, Any] = {}

    # 1. All Locations
    daily_all = (
        df.groupby("transaction_day", as_index=True)
        .agg(sales=("Total_Sales", "sum"), qty=("transaction_qty", "sum"))
        .reindex(full_range, fill_value=0.0)
        .fillna(0.0)
    )
    fc_all, met_all = _forecast_single_scope(daily_all, "All Locations")
    all_forecasts.append(fc_all)
    all_metrics["All Locations"] = met_all

    # 2. Per Store Location
    for store_name in sorted(df["store_location"].unique()):
        sub = df[df["store_location"] == store_name]
        daily_store = (
            sub.groupby("transaction_day", as_index=True)
            .agg(sales=("Total_Sales", "sum"), qty=("transaction_qty", "sum"))
            .reindex(full_range, fill_value=0.0)
            .fillna(0.0)
        )
        fc_store, met_store = _forecast_single_scope(daily_store, store_name)
        all_forecasts.append(fc_store)
        all_metrics[store_name] = met_store

    forecast_results = pd.concat(all_forecasts, ignore_index=True)
    return forecast_results, all_metrics


# ==============================================================================
# 5. PIPELINE ORCHESTRATOR & PENYIMPANAN HASIL
# ==============================================================================
def run_pipeline(
    source: str | Path | pd.DataFrame = DEFAULT_DATA_FILE,
    output_dir: str | Path | None = DEFAULT_OUTPUT_DIR,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """
    Menjalankan seluruh pipeline AI dari dataset mentah dan mengembalikan dictionary
    tabel ringkas serta metrik model. Jika `save_outputs=True`, menyimpan semua hasil
    ke `output_dir` agar `app.py` terbuka dalam < 2 detik.
    """
    df_raw = load_raw_dataset(source)
    df = clean_and_engineer_features(df_raw)

    # Ringkasan harian per cabang & SKU (sangat ringan untuk filtering real-time di UI)
    product_daily_store = (
        df.groupby(
            [
                "transaction_day",
                "store_location",
                "product_category",
                "product_type",
                "product_detail",
            ],
            as_index=False,
        )
        .agg(
            total_qty=("transaction_qty", "sum"),
            total_sales=("Total_Sales", "sum"),
            estimated_cogs=("Estimated_COGS", "sum"),
            net_profit=("Net_Profit", "sum"),
            cogs_ratio=("COGS_Ratio", "first"),
        )
        .rename(columns={"transaction_day": "transaction_date"})
    )

    # Pola jam & hari puncak untuk rekomendasi Dynamic Restocking
    hourly_pattern = (
        df.groupby(
            ["store_location", "product_category", "Day_Name", "Day_Num", "Is_Weekend", "Hour"],
            as_index=False,
        )
        .agg(
            total_qty=("transaction_qty", "sum"),
            total_sales=("Total_Sales", "sum"),
            tx_count=("transaction_id", "count"),
        )
    )

    # Mesin AI 1: ABC-XYZ Global
    abc_xyz_summary = compute_abc_xyz(
        product_daily_store,
        date_min=df["transaction_day"].min(),
        date_max=df["transaction_day"].max(),
    )

    # Mesin AI 2: Market Basket Analysis (FP-Growth)
    bundling_rules, simulator_rules = run_market_basket_fpgrowth(df)

    # Mesin AI 3: Time-Series Forecasting & Safety Stock
    forecast_results, model_metrics = run_forecasting_all_scopes(df)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows_cleaned": int(len(df)),
        "total_baskets": int(df["Basket_ID"].nunique()),
        "date_min": df["transaction_day"].min().strftime("%Y-%m-%d"),
        "date_max": df["transaction_day"].max().strftime("%Y-%m-%d"),
        "stores": sorted(df["store_location"].unique().tolist()),
        "categories": sorted(df["product_category"].unique().tolist()),
        "default_cogs_map": {
            cat: float(
                df.loc[df["product_category"] == cat, "COGS_Ratio"].iloc[0]
            )
            for cat in sorted(df["product_category"].unique())
        },
        "bundling_rules_count": int(len(bundling_rules)),
        "simulator_rules_count": int(len(simulator_rules)),
        "data_classification": "synthetic_demo" if any("Kopi Senja" in str(x) for x in df["store_location"].unique()) else "unverified_source",
        "basket_id_method": df.attrs.get("basket_id_method", "inferred_store_datetime_minute_not_verified_receipt"),
        "cogs_method": "estimated_category_ratio; replace with actual recipe/BOM costs for financial claims",
        "forecast_method": "Holt-Winters with chronological holdout; metrics are None when history is insufficient",
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "test_split_days": TEST_SPLIT_DAYS,
        "lead_time_days_assumption": LEAD_TIME_DAYS,
        "service_level_z_assumption": Z_SCORE_95,
    }

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        abc_xyz_summary.to_csv(out_path / "abc_xyz_summary.csv", index=False)
        bundling_rules.to_csv(out_path / "bundling_rules.csv", index=False)
        forecast_results.to_csv(out_path / "forecast_results.csv", index=False)

        with open(out_path / "model_metrics.json", "w", encoding="utf-8") as f:
            json.dump(model_metrics, f, indent=2, ensure_ascii=False)

        with open(out_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        # File ringkas tambahan untuk responsivitas UI < 100ms saat filter & slider berubah
        product_daily_store.to_parquet(out_path / "product_daily_store.parquet", index=False)
        hourly_pattern.to_parquet(out_path / "hourly_pattern.parquet", index=False)
        simulator_rules.to_parquet(out_path / "simulator_rules.parquet", index=False)

    return {
        "abc_xyz_summary": abc_xyz_summary,
        "bundling_rules": bundling_rules,
        "simulator_rules": simulator_rules,
        "forecast_results": forecast_results,
        "model_metrics": model_metrics,
        "product_daily_store": product_daily_store,
        "hourly_pattern": hourly_pattern,
        "metadata": metadata,
    }


def load_processed_data(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    """Memuat seluruh artefak hasil olahan dari `processed_data/` secara instan."""
    out_path = Path(output_dir)
    required_files = [
        out_path / "abc_xyz_summary.csv",
        out_path / "bundling_rules.csv",
        out_path / "forecast_results.csv",
        out_path / "model_metrics.json",
        out_path / "metadata.json",
        out_path / "product_daily_store.parquet",
        out_path / "hourly_pattern.parquet",
        out_path / "simulator_rules.parquet",
    ]
    if not all(p.exists() for p in required_files):
        return run_pipeline(DEFAULT_DATA_FILE, output_dir=out_path, save_outputs=True)

    abc_xyz_summary = pd.read_csv(out_path / "abc_xyz_summary.csv")
    bundling_rules = pd.read_csv(out_path / "bundling_rules.csv")
    forecast_results = pd.read_csv(out_path / "forecast_results.csv")
    forecast_results["date"] = pd.to_datetime(forecast_results["date"])

    product_daily_store = pd.read_parquet(out_path / "product_daily_store.parquet")
    product_daily_store["transaction_date"] = pd.to_datetime(product_daily_store["transaction_date"])
    hourly_pattern = pd.read_parquet(out_path / "hourly_pattern.parquet")
    simulator_rules = pd.read_parquet(out_path / "simulator_rules.parquet")

    with open(out_path / "model_metrics.json", "r", encoding="utf-8") as f:
        model_metrics = json.load(f)
    with open(out_path / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "abc_xyz_summary": abc_xyz_summary,
        "bundling_rules": bundling_rules,
        "simulator_rules": simulator_rules,
        "forecast_results": forecast_results,
        "model_metrics": model_metrics,
        "product_daily_store": product_daily_store,
        "hourly_pattern": hourly_pattern,
        "metadata": metadata,
    }


if __name__ == "__main__":
    print("[SmartStock & Promo-AI] Memulai prapemrosesan & pelatihan model...")
    result = run_pipeline(DEFAULT_DATA_FILE, DEFAULT_OUTPUT_DIR, save_outputs=True)
    meta = result["metadata"]
    met_all = result["model_metrics"]["All Locations"]
    print(
        f"Selesai! Baris bersih: {meta['total_rows_cleaned']:,} | "
        f"Periode: {meta['date_min']} s.d. {meta['date_max']} | "
        f"Aturan Bundling: {meta['bundling_rules_count']} (Simulator: {meta['simulator_rules_count']})"
    )
    print(
        f"Holt-Winters (All Locations) -> MAPE: {met_all['mape_pct']:.2f}%, "
        f"RMSE: ${met_all['rmse']:,.2f}, "
        f"Safety Stock: ${met_all['safety_stock_sales']:,.2f}/hari ({met_all['safety_stock_qty']:,.0f} unit)"
    )
