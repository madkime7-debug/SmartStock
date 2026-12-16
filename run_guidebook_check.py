"""Jalankan pipeline dan buat berkas bukti analisis untuk persiapan poster."""
from pathlib import Path
import json
import pandas as pd
from prep_model import DEFAULT_DATA_FILE, DEFAULT_OUTPUT_DIR, run_pipeline
from guidebook_analysis import build_evidence_report

BASE_DIR = Path(__file__).resolve().parent


def main():
    if not DEFAULT_DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DEFAULT_DATA_FILE}")
    raw = pd.read_excel(DEFAULT_DATA_FILE) if DEFAULT_DATA_FILE.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(DEFAULT_DATA_FILE)
    result = run_pipeline(raw, output_dir=DEFAULT_OUTPUT_DIR, save_outputs=True)
    report = build_evidence_report(result)
    report_path = BASE_DIR / "processed_data" / "guidebook_evidence_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    quality = {
        "source_file": DEFAULT_DATA_FILE.name,
        "rows_raw": int(len(raw)),
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_cells": int(raw.isna().sum().sum()),
        "date_start": result["metadata"]["date_min"],
        "date_end": result["metadata"]["date_max"],
        "clean_rows": result["metadata"]["total_rows_cleaned"],
        "data_classification": result["metadata"]["data_classification"],
        "basket_id_method": result["metadata"]["basket_id_method"],
        "cogs_method": result["metadata"]["cogs_method"],
        "notes": [
            "Data pada workbook Kopi Senja diklasifikasikan sebagai data simulasi sesuai deklarasi proyek.",
            "Jangan klaim simulasi sebagai data transaksi UMKM nyata.",
            "Ganti fallback basket minute dengan receipt_id/order_id untuk validitas Market Basket Analysis.",
            "Lengkapi daftar sumber data dan deklarasi AI sebelum pengumpulan poster.",
        ],
    }
    quality_path = BASE_DIR / "processed_data" / "data_quality_report.json"
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Selesai. File laporan:")
    print(report_path)
    print(quality_path)
    print("Periode:", quality["date_start"], "s.d.", quality["date_end"])
    print("Baris bersih:", quality["clean_rows"])
    print("Klasifikasi:", quality["data_classification"])


if __name__ == "__main__":
    main()
