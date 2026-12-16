"""Analisis pendukung poster ilmiah SmartStock & Promo-AI.

Semua keluaran adalah analisis deskriptif/simulasi dari data yang diberikan.
Tidak mengubah simulasi menjadi klaim dampak UMKM nyata.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def build_evidence_report(bundle: dict[str, Any]) -> dict[str, Any]:
    """Buat ringkasan insight yang dapat ditelusuri ke tabel hasil pipeline."""
    daily = bundle.get("product_daily_store", pd.DataFrame()).copy()
    abc = bundle.get("abc_xyz_summary", pd.DataFrame()).copy()
    metrics = bundle.get("model_metrics", {})
    metadata = bundle.get("metadata", {})
    insights: list[str] = []

    if not daily.empty:
        total_sales = float(daily["total_sales"].sum())
        total_qty = float(daily["total_qty"].sum())
        total_profit_est = float(daily["net_profit"].sum())
        top = daily.groupby("product_detail")["total_sales"].sum().sort_values(ascending=False)
        if total_sales > 0 and not top.empty:
            share = float(top.iloc[0] / total_sales * 100)
            insights.append(
                f"Produk dengan omzet terbesar adalah {top.index[0]}, menyumbang {share:.1f}% dari total omzet pada dataset yang dianalisis."
            )
        insights.append(
            f"Dataset memuat {len(daily):,} agregat produk-hari, {total_qty:,.0f} unit terjual, "
            f"dan omzet Rp{total_sales:,.0f}. Estimasi laba kotor berbasis rasio HPP kategori adalah Rp{total_profit_est:,.0f}; bukan laba aktual."
        )
    else:
        total_sales = total_qty = total_profit_est = 0.0

    if not abc.empty and "segment" in abc.columns:
        counts = abc["segment"].value_counts()
        if not counts.empty:
            insights.append(
                f"Segmen ABC-XYZ terbanyak adalah {counts.index[0]} dengan {int(counts.iloc[0])} produk. "
                "Klasifikasi ini menggambarkan kontribusi dan kestabilan permintaan pada periode data, bukan kondisi stok fisik saat ini."
            )
        if "is_dead_stock" in abc.columns:
            dead = abc[abc["is_dead_stock"]]
            if not dead.empty:
                insights.append(
                    f"Terdapat {len(dead)} produk pada kelompok BZ/CZ yang perlu ditinjau; rekomendasi penanganan harus diverifikasi dengan stok fisik dan tanggal kedaluwarsa."
                )

    forecast_findings = {}
    for scope, m in metrics.items():
        forecast_findings[scope] = {
            k: m.get(k) for k in ["mape_pct", "mae", "rmse", "wape_pct", "smape_pct", "naive_mae", "model_beats_naive_mae", "evaluation_status"]
        }
        if m.get("evaluation_status") == "evaluated_holdout":
            verdict = "lebih baik" if m.get("model_beats_naive_mae") else "belum mengungguli"
            insights.append(
                f"Forecasting {scope}: MAE Rp{m['mae']:,.2f}; model {verdict} baseline naif berdasarkan MAE holdout. WAPE {m['wape_pct']:.2f}%."
            )
        else:
            insights.append(f"Forecasting {scope}: data historis belum cukup untuk evaluasi holdout yang layak.")

    return {
        "report_type": "descriptive_and_simulation_only",
        "data_classification": metadata.get("data_classification", "unverified_source"),
        "period_start": metadata.get("date_min"),
        "period_end": metadata.get("date_max"),
        "clean_rows": metadata.get("total_rows_cleaned"),
        "basket_count": metadata.get("total_baskets"),
        "basket_id_method": metadata.get("basket_id_method"),
        "cogs_method": metadata.get("cogs_method"),
        "forecast_metrics": forecast_findings,
        "insights": insights,
        "limitations": [
            "Data simulasi tidak membuktikan dampak nyata pada UMKM.",
            "Rasio HPP kategori merupakan estimasi; laba/margin aktual memerlukan biaya bahan dan resep yang tervalidasi.",
            "Basket yang dibentuk dari waktu per menit dapat menggabungkan struk berbeda; gunakan receipt_id/order_id dari POS untuk Market Basket Analysis yang valid.",
            "Forecast hanya dievaluasi pada holdout kronologis; hasil tidak menjamin performa di periode atau outlet lain.",
        ],
    }


def simulate_bundle_economics(
    base_revenue: float,
    base_cost: float,
    discount_pct: float,
    expected_extra_units: int,
    unit_price: float,
    unit_variable_cost: float,
) -> dict[str, float | bool]:
    """Simulasi skenario; bukan estimasi dampak aktual. Harga/biaya harus diisi pengguna."""
    values = [base_revenue, base_cost, discount_pct, expected_extra_units, unit_price, unit_variable_cost]
    if any(float(x) < 0 for x in values):
        raise ValueError("Semua input simulasi harus bernilai >= 0")
    if discount_pct >= 100:
        raise ValueError("Diskon harus kurang dari 100%")
    promo_revenue = base_revenue + expected_extra_units * unit_price * (1 - discount_pct / 100)
    promo_cost = base_cost + expected_extra_units * unit_variable_cost
    baseline_profit = base_revenue - base_cost
    promo_profit = promo_revenue - promo_cost
    return {
        "baseline_profit": round(baseline_profit, 2),
        "scenario_profit": round(promo_profit, 2),
        "profit_difference": round(promo_profit - baseline_profit, 2),
        "scenario_margin_pct": round(promo_profit / promo_revenue * 100, 2) if promo_revenue else 0.0,
        "scenario_is_profitable_vs_baseline": bool(promo_profit >= baseline_profit),
    }


def save_evidence_report(bundle: dict[str, Any], output_file: str | Path = "guidebook_evidence_report.json") -> Path:
    report = build_evidence_report(bundle)
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
