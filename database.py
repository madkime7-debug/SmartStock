"""
database.py
-----------
Manajemen database SQLite lokal (`smartstock.db`) untuk operasional nyata UMKM:
  1. `ingredients`: Master bahan baku & satuan dasar (gram, ml, pcs) + batas stok minimum
  2. `ingredient_batches`: Stok bahan baku masuk lengkap dengan tanggal kadaluarsa (expired_date),
     jumlah awal/sisa (dalam satuan dasar maupun input kg/liter/gram/ml/pcs), dan harga beli (HPP)
  3. `menus` & `menu_recipes`: Katalog menu jual (harga otomatis) beserta takaran resep (BOM)
     sehingga saat transaksi terjadi, stok bahan baku berkurang otomatis (FIFO berdasarkan expired terdekat)
  4. `transactions`: Riwayat penjualan kasir (POS) & impor dataset
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
import sqlite3

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "smartstock.db"
DEFAULT_SINGLE_OUTLET_DATASET = BASE_DIR / "SmartStock_UMKM_Pro_dataset_1_outlet_umkm.xlsx"

# Konversi satuan input ke satuan dasar (gram, ml, pcs)
UNIT_CONVERSIONS: dict[str, tuple[str, float]] = {
    "gram": ("gram", 1.0),
    "kilogram (kg)": ("gram", 1000.0),
    "ml": ("ml", 1.0),
    "liter": ("ml", 1000.0),
    "pcs / buah": ("pcs", 1.0),
    "lusin (12 pcs)": ("pcs", 12.0),
}


def to_base_unit(qty: float, input_unit: str) -> tuple[float, str]:
    """Mengonversi satuan input (kg, liter, gram, ml, pcs, lusin) ke satuan dasar."""
    base_unit, factor = UNIT_CONVERSIONS.get(input_unit, ("gram", 1.0))
    return float(qty) * factor, base_unit


def format_stock_qty(base_qty: float, base_unit: str) -> str:
    """Menampilkan stok dalam format mudah dibaca (otomatis kg/liter jika >= 1000)."""
    if base_unit == "gram":
        if abs(base_qty) >= 1000:
            return f"{base_qty / 1000:,.2f} kg ({base_qty:,.0f} g)".replace(",", ".")
        return f"{base_qty:,.0f} gram".replace(",", ".")
    if base_unit == "ml":
        if abs(base_qty) >= 1000:
            return f"{base_qty / 1000:,.2f} liter ({base_qty:,.0f} ml)".replace(",", ".")
        return f"{base_qty:,.0f} ml".replace(",", ".")
    return f"{base_qty:,.0f} pcs".replace(",", ".")


@contextmanager
def get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Inisialisasi seluruh tabel operasional UMKM & seed awal bila masih kosong."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id INTEGER NOT NULL,
                transaction_date TEXT NOT NULL,
                transaction_time TEXT NOT NULL,
                transaction_qty REAL NOT NULL,
                store_id INTEGER NOT NULL,
                store_location TEXT NOT NULL,
                product_id INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                product_category TEXT NOT NULL,
                product_type TEXT NOT NULL,
                product_detail TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions (transaction_date);

            CREATE TABLE IF NOT EXISTS ingredients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                base_unit TEXT NOT NULL,
                min_stock_base REAL NOT NULL DEFAULT 500,
                cost_per_base_unit REAL NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ingredient_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ingredient_id INTEGER NOT NULL,
                batch_code TEXT NOT NULL,
                qty_initial_base REAL NOT NULL,
                qty_remaining_base REAL NOT NULL,
                expired_date TEXT NOT NULL,
                purchase_cost_total REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (ingredient_id) REFERENCES ingredients(id)
            );

            CREATE TABLE IF NOT EXISTS menus (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                menu_name TEXT UNIQUE NOT NULL,
                category TEXT NOT NULL,
                selling_price REAL NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS menu_recipes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                menu_id INTEGER NOT NULL,
                ingredient_id INTEGER NOT NULL,
                qty_required_base REAL NOT NULL,
                UNIQUE(menu_id, ingredient_id),
                FOREIGN KEY (menu_id) REFERENCES menus(id),
                FOREIGN KEY (ingredient_id) REFERENCES ingredients(id)
            );
            """
        )
        conn.commit()

        # Seed master bahan baku & menu default jika tabel bahan baku masih kosong
        ing_cnt = conn.execute("SELECT COUNT(*) AS c FROM ingredients").fetchone()["c"]
        if ing_cnt == 0:
            _seed_default_inventory_and_menus(conn)


def _seed_default_inventory_and_menus(conn: sqlite3.Connection) -> None:
    """Mengisi contoh bahan baku, batch expired, dan resep menu realistis UMKM Kedai Kopi."""
    now_iso = datetime.now(timezone.utc).isoformat()
    today = datetime.now().date()

    # (nama, base_unit, min_stock_base, cost_per_base_unit, initial_batch_base, exp_days_from_now)
    default_ingredients = [
        ("Biji Kopi Espresso Blend", "gram", 1000.0, 220.0, 5000.0, 60),
        ("Gula Aren Cair", "gram", 1000.0, 35.0, 4000.0, 45),
        ("Susu UHT Full Cream", "ml", 2000.0, 19.0, 12000.0, 25),
        ("Bubuk Matcha Jepang", "gram", 300.0, 350.0, 1200.0, 90),
        ("Sirup Leci", "ml", 500.0, 85.0, 2000.0, 120),
        ("Teh Hitam & Chamomile", "gram", 300.0, 180.0, 1500.0, 150),
        ("Adonan Butter Croissant", "pcs", 10.0, 9500.0, 45.0, 5),
        ("Adonan Almond Danish", "pcs", 8.0, 11500.0, 30.0, 4),
        ("Choco Chip Cookies Pack", "pcs", 12.0, 6500.0, 50.0, 21),
        ("Bubuk Belgian Dark Choco", "gram", 500.0, 160.0, 2500.0, 90),
        ("Cup & Tutup Plastik 14oz", "pcs", 50.0, 950.0, 300.0, 365),
    ]

    ing_id_map: dict[str, int] = {}
    for name, b_unit, min_stk, cost_u, init_qty, exp_days in default_ingredients:
        cur = conn.execute(
            """
            INSERT INTO ingredients (name, base_unit, min_stock_base, cost_per_base_unit, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name, b_unit, min_stk, cost_u, now_iso),
        )
        ing_id = int(cur.lastrowid)
        ing_id_map[name] = ing_id
        exp_str = (today + timedelta(days=exp_days)).strftime("%Y-%m-%d")
        conn.execute(
            """
            INSERT INTO ingredient_batches
            (ingredient_id, batch_code, qty_initial_base, qty_remaining_base, expired_date, purchase_cost_total, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ing_id,
                f"BATCH-{today.strftime('%y%m')}-{ing_id:02d}",
                init_qty,
                init_qty,
                exp_str,
                round(init_qty * cost_u, 0),
                now_iso,
            ),
        )

    # Master Menu + Resep Takaran (BOM)
    default_menus: list[tuple[str, str, float, list[tuple[str, float]]]] = [
        (
            "Kopi Susu Gula Aren",
            "Kopi Seduh",
            22000,
            [
                ("Biji Kopi Espresso Blend", 18.0),
                ("Gula Aren Cair", 25.0),
                ("Susu UHT Full Cream", 120.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Caffe Latte",
            "Kopi Seduh",
            25000,
            [
                ("Biji Kopi Espresso Blend", 18.0),
                ("Susu UHT Full Cream", 150.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Americano Iced",
            "Kopi Seduh",
            18000,
            [
                ("Biji Kopi Espresso Blend", 18.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Matcha Latte",
            "Teh & Non-Kopi",
            26000,
            [
                ("Bubuk Matcha Jepang", 12.0),
                ("Susu UHT Full Cream", 150.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Lychee Iced Tea",
            "Teh & Non-Kopi",
            20000,
            [
                ("Teh Hitam & Chamomile", 5.0),
                ("Sirup Leci", 30.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Chamomile Honey Tea",
            "Teh & Non-Kopi",
            24000,
            [
                ("Teh Hitam & Chamomile", 6.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Belgian Dark Choco",
            "Cokelat Seduh",
            27000,
            [
                ("Bubuk Belgian Dark Choco", 25.0),
                ("Susu UHT Full Cream", 140.0),
                ("Cup & Tutup Plastik 14oz", 1.0),
            ],
        ),
        (
            "Butter Croissant",
            "Roti & Kue",
            24000,
            [("Adonan Butter Croissant", 1.0)],
        ),
        (
            "Almond Danish",
            "Roti & Kue",
            28000,
            [("Adonan Almond Danish", 1.0)],
        ),
        (
            "Choco Chip Cookies",
            "Roti & Kue",
            15000,
            [("Choco Chip Cookies Pack", 1.0)],
        ),
        (
            "Biji Kopi Toraja 200g",
            "Biji Kopi & Retail",
            75000,
            [("Biji Kopi Espresso Blend", 200.0)],
        ),
    ]

    for m_name, m_cat, m_price, recipe_list in default_menus:
        cur = conn.execute(
            """
            INSERT INTO menus (menu_name, category, selling_price, is_active, created_at)
            VALUES (?, ?, ?, 1, ?)
            """,
            (m_name, m_cat, m_price, now_iso),
        )
        m_id = int(cur.lastrowid)
        for ing_name, req_qty in recipe_list:
            if ing_name in ing_id_map:
                conn.execute(
                    """
                    INSERT INTO menu_recipes (menu_id, ingredient_id, qty_required_base)
                    VALUES (?, ?, ?)
                    """,
                    (m_id, ing_id_map[ing_name], req_qty),
                )
    conn.commit()


# ==============================================================================
# MANAJEMEN BAHAN BAKU & BATCH KADALUARSA (KELOLA STOK)
# ==============================================================================
def get_ingredients_summary(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Mengambil ringkasan stok bahan baku saat ini beserta tanggal kadaluarsa terdekat."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                i.id AS ingredient_id,
                i.name AS ingredient_name,
                i.base_unit,
                i.min_stock_base,
                i.cost_per_base_unit,
                COALESCE(SUM(CASE WHEN b.qty_remaining_base > 0 THEN b.qty_remaining_base ELSE 0 END), 0) AS total_stock_base,
                MIN(CASE WHEN b.qty_remaining_base > 0 THEN b.expired_date ELSE NULL END) AS nearest_expired
            FROM ingredients i
            LEFT JOIN ingredient_batches b ON i.id = b.ingredient_id
            GROUP BY i.id, i.name, i.base_unit, i.min_stock_base, i.cost_per_base_unit
            ORDER BY i.name ASC
            """,
            conn,
        )
    return df


def get_ingredient_batches(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Mengambil seluruh batch stok bahan baku beserta status kadaluarsa."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                b.id AS batch_id,
                b.batch_code,
                i.id AS ingredient_id,
                i.name AS ingredient_name,
                i.base_unit,
                b.qty_initial_base,
                b.qty_remaining_base,
                b.expired_date,
                b.purchase_cost_total,
                b.created_at
            FROM ingredient_batches b
            JOIN ingredients i ON i.id = b.ingredient_id
            ORDER BY b.expired_date ASC, b.id ASC
            """,
            conn,
        )
    return df


def add_ingredient_stock_batch(
    ingredient_name: str,
    input_qty: float,
    input_unit: str,
    expired_date: str,
    purchase_cost_total: float = 0.0,
    min_stock_input: float | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """
    Menambahkan stok bahan baku baru (otomatis membuat master bahan jika baru)
    lengkap dengan tanggal expired dan konversi satuan (gram, kg, ml, liter, pcs).
    """
    init_db(db_path)
    clean_name = ingredient_name.strip()
    if not clean_name or input_qty <= 0:
        raise ValueError("Nama bahan baku dan jumlah stok harus valid (> 0).")

    qty_base, base_unit = to_base_unit(input_qty, input_unit)
    min_base = (
        to_base_unit(min_stock_input, input_unit)[0]
        if (min_stock_input is not None and min_stock_input > 0)
        else (500.0 if base_unit in {"gram", "ml"} else 10.0)
    )
    unit_cost = (purchase_cost_total / qty_base) if (purchase_cost_total > 0 and qty_base > 0) else 0.0
    now_iso = datetime.now(timezone.utc).isoformat()

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, base_unit, cost_per_base_unit FROM ingredients WHERE LOWER(name) = LOWER(?)",
            (clean_name,),
        ).fetchone()

        if row:
            ing_id = int(row["id"])
            existing_unit = str(row["base_unit"])
            if existing_unit != base_unit:
                raise ValueError(
                    f"Bahan '{clean_name}' sudah terdaftar dengan satuan dasar '{existing_unit}'. "
                    f"Gunakan satuan yang sejenis ({existing_unit})."
                )
            new_cost = unit_cost if unit_cost > 0 else float(row["cost_per_base_unit"])
            if min_stock_input is not None and min_stock_input > 0:
                conn.execute(
                    "UPDATE ingredients SET min_stock_base = ?, cost_per_base_unit = ?, updated_at = ? WHERE id = ?",
                    (min_base, new_cost, now_iso, ing_id),
                )
            else:
                conn.execute(
                    "UPDATE ingredients SET cost_per_base_unit = ?, updated_at = ? WHERE id = ?",
                    (new_cost, now_iso, ing_id),
                )
        else:
            cur = conn.execute(
                """
                INSERT INTO ingredients (name, base_unit, min_stock_base, cost_per_base_unit, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, base_unit, min_base, unit_cost, now_iso),
            )
            ing_id = int(cur.lastrowid)

        batch_code = f"IN-{datetime.now().strftime('%y%m%d-%H%M')}-{ing_id}"
        conn.execute(
            """
            INSERT INTO ingredient_batches
            (ingredient_id, batch_code, qty_initial_base, qty_remaining_base, expired_date, purchase_cost_total, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ing_id,
                batch_code,
                qty_base,
                qty_base,
                expired_date,
                float(purchase_cost_total),
                now_iso,
            ),
        )
        conn.commit()

    return {
        "ingredient_name": clean_name,
        "qty_base": qty_base,
        "base_unit": base_unit,
        "batch_code": batch_code,
    }


def delete_batch_by_id(batch_id: int, db_path: Path | str = DB_PATH) -> bool:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM ingredient_batches WHERE id = ?", (batch_id,))
        conn.commit()
        return cur.rowcount > 0


# ==============================================================================
# MANAJEMEN KATALOG MENU & RESEP BAHAN BAKU (BOM)
# ==============================================================================
def get_menus_with_recipes(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Mengambil daftar menu aktif beserta estimasi HPP dari resep & kapasitas porsi tersedia."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        menus_df = pd.read_sql_query(
            """
            SELECT id AS menu_id, menu_name, category, selling_price, is_active
            FROM menus
            WHERE is_active = 1
            ORDER BY category ASC, menu_name ASC
            """,
            conn,
        )
        recipes_df = pd.read_sql_query(
            """
            SELECT
                r.menu_id,
                r.ingredient_id,
                i.name AS ingredient_name,
                i.base_unit,
                r.qty_required_base,
                i.cost_per_base_unit,
                COALESCE(SUM(CASE WHEN b.qty_remaining_base > 0 THEN b.qty_remaining_base ELSE 0 END), 0) AS avail_base
            FROM menu_recipes r
            JOIN ingredients i ON i.id = r.ingredient_id
            LEFT JOIN ingredient_batches b ON b.ingredient_id = i.id
            GROUP BY r.menu_id, r.ingredient_id, i.name, i.base_unit, r.qty_required_base, i.cost_per_base_unit
            """,
            conn,
        )

    if menus_df.empty:
        return pd.DataFrame()

    hpp_list = []
    max_portions_list = []
    recipe_summary_list = []

    for _, m in menus_df.iterrows():
        mid = int(m["menu_id"])
        sub = recipes_df[recipes_df["menu_id"] == mid]
        if sub.empty:
            hpp_list.append(round(float(m["selling_price"]) * 0.40, 0))
            max_portions_list.append(999)
            recipe_summary_list.append("Belum diatur resep bahan baku")
        else:
            hpp_val = float((sub["qty_required_base"] * sub["cost_per_base_unit"]).sum())
            portions = [
                int(r["avail_base"] // r["qty_required_base"])
                for _, r in sub.iterrows()
                if r["qty_required_base"] > 0
            ]
            max_p = min(portions) if portions else 0
            desc = ", ".join(
                f"{r['ingredient_name']} ({r['qty_required_base']:g} {r['base_unit']})"
                for _, r in sub.iterrows()
            )
            hpp_list.append(round(hpp_val, 0))
            max_portions_list.append(max_p)
            recipe_summary_list.append(desc)

    menus_df["hpp_resep"] = hpp_list
    menus_df["max_porsi_tersedia"] = max_portions_list
    menus_df["komposisi_resep"] = recipe_summary_list
    return menus_df


def get_recipe_details_for_menu(menu_id: int, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                r.id AS recipe_id,
                r.menu_id,
                r.ingredient_id,
                i.name AS ingredient_name,
                i.base_unit,
                r.qty_required_base,
                i.cost_per_base_unit
            FROM menu_recipes r
            JOIN ingredients i ON i.id = r.ingredient_id
            WHERE r.menu_id = ?
            """,
            conn,
            params=(menu_id,),
        )


def upsert_menu_and_recipe(
    menu_name: str,
    category: str,
    selling_price: float,
    recipe_items: list[dict[str, Any]],
    db_path: Path | str = DB_PATH,
) -> int:
    """Menyimpan atau memperbarui menu baru beserta komposisi takaran bahan bakunya."""
    init_db(db_path)
    clean_menu = menu_name.strip()
    if not clean_menu or selling_price <= 0:
        raise ValueError("Nama menu dan harga jual wajib diisi (> 0).")

    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id FROM menus WHERE LOWER(menu_name) = LOWER(?)", (clean_menu,)
        ).fetchone()
        if row:
            menu_id = int(row["id"])
            conn.execute(
                "UPDATE menus SET category = ?, selling_price = ?, is_active = 1 WHERE id = ?",
                (category.strip(), float(selling_price), menu_id),
            )
            conn.execute("DELETE FROM menu_recipes WHERE menu_id = ?", (menu_id,))
        else:
            cur = conn.execute(
                """
                INSERT INTO menus (menu_name, category, selling_price, is_active, created_at)
                VALUES (?, ?, ?, 1, ?)
                """,
                (clean_menu, category.strip(), float(selling_price), now_iso),
            )
            menu_id = int(cur.lastrowid)

        for item in recipe_items:
            ing_id = int(item["ingredient_id"])
            qty_base = float(item["qty_required_base"])
            if qty_base > 0:
                conn.execute(
                    """
                    INSERT INTO menu_recipes (menu_id, ingredient_id, qty_required_base)
                    VALUES (?, ?, ?)
                    """,
                    (menu_id, ing_id, qty_base),
                )
        conn.commit()
    return menu_id


def _deduct_ingredients_fifo(
    conn: sqlite3.Connection,
    menu_name: str,
    sold_qty: float,
) -> list[str]:
    """
    Mengurangi stok bahan baku secara otomatis berdasarkan resep menu yang terjual,
    memprioritaskan batch dengan tanggal expired paling dekat (FEFO/FIFO).
    """
    warnings_list: list[str] = []
    menu_row = conn.execute(
        "SELECT id FROM menus WHERE LOWER(menu_name) = LOWER(?)", (menu_name.strip(),)
    ).fetchone()
    if not menu_row:
        return warnings_list

    menu_id = int(menu_row["id"])
    recipes = conn.execute(
        """
        SELECT r.ingredient_id, r.qty_required_base, i.name AS ing_name, i.base_unit
        FROM menu_recipes r
        JOIN ingredients i ON i.id = r.ingredient_id
        WHERE r.menu_id = ?
        """,
        (menu_id,),
    ).fetchall()

    for rec in recipes:
        ing_id = int(rec["ingredient_id"])
        total_needed = float(rec["qty_required_base"]) * float(sold_qty)
        ing_name = str(rec["ing_name"])
        b_unit = str(rec["base_unit"])

        batches = conn.execute(
            """
            SELECT id, qty_remaining_base
            FROM ingredient_batches
            WHERE ingredient_id = ? AND qty_remaining_base > 0
            ORDER BY expired_date ASC, id ASC
            """,
            (ing_id,),
        ).fetchall()

        remaining_to_deduct = total_needed
        for b in batches:
            if remaining_to_deduct <= 0:
                break
            b_id = int(b["id"])
            avail = float(b["qty_remaining_base"])
            take = min(avail, remaining_to_deduct)
            conn.execute(
                "UPDATE ingredient_batches SET qty_remaining_base = ? WHERE id = ?",
                (round(avail - take, 4), b_id),
            )
            remaining_to_deduct -= take

        if remaining_to_deduct > 1e-6:
            warnings_list.append(
                f"Stok '{ing_name}' kurang {remaining_to_deduct:g} {b_unit} saat pemotongan otomatis."
            )

    return warnings_list


# ==============================================================================
# TRANSAKSI KASIR (POS) & IMPOR DATA
# ==============================================================================
def _next_ids(conn: sqlite3.Connection) -> tuple[int, dict[str, int], dict[str, int]]:
    row = conn.execute(
        "SELECT COALESCE(MAX(transaction_id), 0) AS max_tx FROM transactions"
    ).fetchone()
    next_tx = int(row["max_tx"]) + 1

    store_rows = conn.execute(
        "SELECT store_location, MAX(store_id) AS sid FROM transactions GROUP BY store_location"
    ).fetchall()
    store_map = {str(r["store_location"]): int(r["sid"]) for r in store_rows}

    prod_rows = conn.execute(
        "SELECT product_detail, MAX(product_id) AS pid FROM transactions GROUP BY product_detail"
    ).fetchall()
    prod_map = {str(r["product_detail"]): int(r["pid"]) for r in prod_rows}

    return next_tx, store_map, prod_map


def insert_receipt_items(
    items: list[dict[str, Any]],
    transaction_date: str,
    transaction_time: str,
    store_location: str,
    deduct_stock: bool = True,
    db_path: Path | str = DB_PATH,
) -> tuple[int, list[str]]:
    """
    Menyimpan 1 struk transaksi kasir ke SQLite & otomatis mengurangi stok bahan baku
    berdasarkan resep masing-masing menu yang dibeli.
    """
    init_db(db_path)
    if not items:
        return 0, []

    now_iso = datetime.now(timezone.utc).isoformat()
    clean_store = store_location.strip() or "Kopi Senja - Sleman"
    stock_warnings: list[str] = []

    with get_connection(db_path) as conn:
        next_tx, store_map, prod_map = _next_ids(conn)
        store_id = store_map.get(clean_store, 1)

        rows_to_insert: list[tuple[Any, ...]] = []
        for idx, item in enumerate(items):
            prod_name = str(item["product_detail"]).strip()
            cat_name = str(item["product_category"]).strip() or "Lainnya"
            type_name = str(item.get("product_type") or cat_name).strip()
            qty = float(item["transaction_qty"])
            price = float(item["unit_price"])

            if qty <= 0 or price <= 0 or not prod_name:
                continue

            if prod_name not in prod_map:
                pid = (max(prod_map.values()) + 1) if prod_map else 1
                prod_map[prod_name] = pid
            else:
                pid = prod_map[prod_name]

            rows_to_insert.append(
                (
                    next_tx + idx,
                    transaction_date,
                    transaction_time,
                    qty,
                    store_id,
                    clean_store,
                    pid,
                    price,
                    cat_name,
                    type_name,
                    prod_name,
                    now_iso,
                )
            )

            if deduct_stock:
                w = _deduct_ingredients_fifo(conn, prod_name, qty)
                stock_warnings.extend(w)

        if rows_to_insert:
            conn.executemany(
                """
                INSERT INTO transactions (
                    transaction_id, transaction_date, transaction_time,
                    transaction_qty, store_id, store_location, product_id,
                    unit_price, product_category, product_type, product_detail, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.commit()
        return len(rows_to_insert), stock_warnings


def bulk_insert_dataframe(
    df: pd.DataFrame,
    price_multiplier: float = 1.0,
    db_path: Path | str = DB_PATH,
) -> int:
    """Impor massal transaksi historis (CSV/XLSX) ke SQLite."""
    init_db(db_path)
    if df.empty:
        return 0

    now_iso = datetime.now(timezone.utc).isoformat()
    work = df.copy()
    work.columns = [str(c).strip().lower().replace(" ", "_") for c in work.columns]

    if "store_location" not in work.columns:
        work["store_location"] = "Kopi Senja - Sleman"
    if "product_type" not in work.columns and "product_category" in work.columns:
        work["product_type"] = work["product_category"]

    work["transaction_qty"] = pd.to_numeric(work["transaction_qty"], errors="coerce")
    work["unit_price"] = pd.to_numeric(work["unit_price"], errors="coerce") * price_multiplier
    work = work.dropna(
        subset=[
            "transaction_date",
            "transaction_time",
            "transaction_qty",
            "store_location",
            "unit_price",
            "product_category",
            "product_detail",
        ]
    ).copy()
    work = work[(work["transaction_qty"] > 0) & (work["unit_price"] > 0)].copy()
    if work.empty:
        return 0

    work["date_str"] = pd.to_datetime(work["transaction_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    work = work[work["date_str"].notna()].copy()
    work["time_str"] = work["transaction_time"].astype(str).str.strip()

    with get_connection(db_path) as conn:
        next_tx, store_map, prod_map = _next_ids(conn)
        rows_to_insert: list[tuple[Any, ...]] = []

        for idx, row in enumerate(work.itertuples(index=False)):
            s_loc = str(getattr(row, "store_location")).strip() or "Kopi Senja - Sleman"
            p_det = str(getattr(row, "product_detail")).strip()
            p_cat = str(getattr(row, "product_category")).strip() or "Lainnya"
            p_type = str(getattr(row, "product_type")).strip() or p_cat

            if s_loc not in store_map:
                store_map[s_loc] = (max(store_map.values()) + 1) if store_map else 1
            if p_det not in prod_map:
                prod_map[p_det] = (max(prod_map.values()) + 1) if prod_map else 1

            rows_to_insert.append(
                (
                    next_tx + idx,
                    str(getattr(row, "date_str")),
                    str(getattr(row, "time_str")),
                    float(getattr(row, "transaction_qty")),
                    store_map[s_loc],
                    s_loc,
                    prod_map[p_det],
                    round(float(getattr(row, "unit_price")), 0),
                    p_cat,
                    p_type,
                    p_det,
                    now_iso,
                )
            )

        if rows_to_insert:
            conn.executemany(
                """
                INSERT INTO transactions (
                    transaction_id, transaction_date, transaction_time,
                    transaction_qty, store_id, store_location, product_id,
                    unit_price, product_category, product_type, product_detail, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.commit()
        return len(rows_to_insert)


def get_transactions(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT
                id AS db_id,
                transaction_id,
                transaction_date,
                transaction_time,
                transaction_qty,
                store_id,
                store_location,
                product_id,
                unit_price,
                product_category,
                product_type,
                product_detail,
                created_at
            FROM transactions
            ORDER BY transaction_date DESC, transaction_time DESC, id DESC
            """,
            conn,
        )


def get_data_signature(db_path: Path | str = DB_PATH) -> str:
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS cnt,
                COALESCE(MAX(id), 0) AS max_id,
                COALESCE(MAX(created_at), '') AS max_ts
            FROM transactions
            """
        ).fetchone()
    if not row:
        return "0:0:"
    return f"{int(row['cnt'])}:{int(row['max_id'])}:{row['max_ts']}"


def delete_transaction_by_id(db_id: int, db_path: Path | str = DB_PATH) -> bool:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM transactions WHERE id = ?", (db_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_transactions(db_path: Path | str = DB_PATH) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM transactions")
        conn.commit()
        return int(cur.rowcount)
